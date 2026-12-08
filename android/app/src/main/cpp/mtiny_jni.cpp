// JNI bridge between the Kotlin app and mtiny::InferenceEngine (core/include/mtiny/api.h).
//
// Lifetime rules, and why they exist:
//
//  * Kotlin never holds a raw pointer. `nativeCreate` returns an opaque id and
//    every entry point looks the handle up in a registry under a mutex. A call
//    that races with `nativeDestroy` therefore finds nothing and returns
//    JNI_FALSE instead of dereferencing freed memory.
//  * The engine itself is a shared_ptr. `nativeDestroy` drops the registry's
//    reference but does not shut the engine down: a generation that is already
//    streaming keeps its own reference and keeps running to a safe stop. The
//    last reference releases it, and ~InferenceEngine() performs the shutdown
//    on whichever thread finished last.
//  * `init` and the engine swap are serialised, so load/destroy cannot overlap.

#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mtiny/api.h"
#include "mtiny/context.h"

#define LOG_TAG "MTinyJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct EngineHandle {
    // Guards `engine`: destroy clears it while a generation may still be using
    // its own copy on the I/O thread.
    std::mutex mutex;
    std::shared_ptr<mtiny::InferenceEngine> engine;

    std::string model_path;
    int max_seq_len = 4096;
    std::atomic<bool> loaded{false};
    std::atomic<bool> cancelled{false};
    std::mutex load_mutex;  // load is not re-entrant
};

std::mutex g_registry_mutex;
std::unordered_map<jlong, std::shared_ptr<EngineHandle>> g_registry;
jlong g_next_id = 0;

jlong register_handle(std::shared_ptr<EngineHandle> handle) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    const jlong id = ++g_next_id;
    g_registry.emplace(id, std::move(handle));
    return id;
}

std::shared_ptr<EngineHandle> lookup_handle(jlong id) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    const auto it = g_registry.find(id);
    return it == g_registry.end() ? nullptr : it->second;
}

std::shared_ptr<EngineHandle> unregister_handle(jlong id) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    const auto it = g_registry.find(id);
    if (it == g_registry.end()) return nullptr;
    std::shared_ptr<EngineHandle> handle = it->second;
    g_registry.erase(it);
    return handle;
}

// Snapshot of the engine, safe against a concurrent destroy.
std::shared_ptr<mtiny::InferenceEngine> borrow_engine(const std::shared_ptr<EngineHandle>& handle) {
    if (handle == nullptr) return nullptr;
    std::lock_guard<std::mutex> lock(handle->mutex);
    return handle->engine;
}

std::string to_string(JNIEnv* env, jstring value) {
    if (value == nullptr) return {};
    const char* chars = env->GetStringUTFChars(value, nullptr);
    std::string out = (chars != nullptr) ? chars : "";
    if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
    return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_mtiny_chat_MtinyNative_nativeCreate(JNIEnv*, jclass) {
    const jlong id = register_handle(std::make_shared<EngineHandle>());
    LOGI("engine handle %lld created", static_cast<long long>(id));
    return id;
}

JNIEXPORT void JNICALL
Java_com_mtiny_chat_MtinyNative_nativeDestroy(JNIEnv*, jclass, jlong id) {
    auto handle = unregister_handle(id);
    if (handle == nullptr) return;

    // Ask any in-flight generation to stop at its next token, then let go of
    // our reference. If a generation still holds the engine, the destructor
    // runs when that call returns - never underneath it.
    handle->cancelled = true;
    {
        std::lock_guard<std::mutex> lock(handle->mutex);
        handle->engine.reset();
    }
    handle->loaded = false;
    LOGI("engine handle %lld destroyed", static_cast<long long>(id));
}

JNIEXPORT jboolean JNICALL
Java_com_mtiny_chat_MtinyNative_nativeLoad(JNIEnv* env, jclass, jlong id,
                                           jstring jpath, jint backend, jint max_seq_len) {
    auto handle = lookup_handle(id);
    if (handle == nullptr) return JNI_FALSE;

    std::lock_guard<std::mutex> load_lock(handle->load_mutex);
    const std::string path = to_string(env, jpath);
    if (path.empty()) return JNI_FALSE;

    LOGI("loading model: %s", path.c_str());

    auto engine = std::make_shared<mtiny::InferenceEngine>();

    mtiny::InferenceConfig config;
    switch (backend) {
        case MTINY_BACKEND_METAL:
            config.backend = mtiny::BackendType::METAL;
            break;
        case MTINY_BACKEND_VULKAN:
            config.backend = mtiny::BackendType::VULKAN;
            break;
        default:
            config.backend = mtiny::BackendType::CPU;
            break;
    }
    config.model_path = path;
    config.max_seq_len = max_seq_len;
    config.use_mmap = true;
    config.max_batch = 1;

    if (!engine->init(config)) {
        LOGE("InferenceEngine::init failed for %s", path.c_str());
        {
            std::lock_guard<std::mutex> lock(handle->mutex);
            handle->engine.reset();
        }
        handle->loaded = false;
        return JNI_FALSE;
    }

    {
        std::lock_guard<std::mutex> lock(handle->mutex);
        handle->engine = engine;
    }
    handle->model_path = path;
    handle->max_seq_len = max_seq_len;
    handle->loaded = true;
    LOGI("model ready");
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_mtiny_chat_MtinyNative_nativeIsLoaded(JNIEnv*, jclass, jlong id) {
    auto handle = lookup_handle(id);
    return (handle != nullptr && handle->loaded.load()) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_com_mtiny_chat_MtinyNative_nativeContextSize(JNIEnv*, jclass, jlong id) {
    auto handle = lookup_handle(id);
    return handle != nullptr ? handle->max_seq_len : 0;
}

JNIEXPORT jboolean JNICALL
Java_com_mtiny_chat_MtinyNative_nativeGenerate(JNIEnv* env, jclass, jlong id, jstring jprompt,
                                               jfloat temperature, jfloat top_p, jint top_k,
                                               jint max_tokens, jobject sink) {
    auto handle = lookup_handle(id);
    if (handle == nullptr || !handle->loaded.load()) return JNI_FALSE;

    // Held for the whole call: even if nativeDestroy runs now, the engine stays
    // alive until this function returns.
    auto engine = borrow_engine(handle);
    if (engine == nullptr) return JNI_FALSE;

    const std::string prompt = to_string(env, jprompt);
    if (prompt.empty()) return JNI_FALSE;

    jclass sink_class = env->GetObjectClass(sink);
    if (sink_class == nullptr) return JNI_FALSE;

    jmethodID on_token = env->GetMethodID(sink_class, "onToken", "(Ljava/lang/String;)V");
    jmethodID on_error = env->GetMethodID(sink_class, "onError", "(Ljava/lang/String;)V");
    if (on_token == nullptr || on_error == nullptr) {
        LOGE("TokenSink is missing onToken/onError");
        env->ExceptionClear();
        env->DeleteLocalRef(sink_class);
        return JNI_FALSE;
    }

    jobject sink_ref = env->NewGlobalRef(sink);
    if (sink_ref == nullptr) {
        env->DeleteLocalRef(sink_class);
        return JNI_FALSE;
    }

    handle->cancelled = false;

    std::vector<int> tokens = engine->tokenize(prompt, true);
    if (tokens.empty()) {
        jstring message = env->NewStringUTF("The prompt produced no tokens.");
        env->CallVoidMethod(sink_ref, on_error, message);
        env->DeleteLocalRef(message);
        env->DeleteGlobalRef(sink_ref);
        env->DeleteLocalRef(sink_class);
        return JNI_FALSE;
    }

    mtiny::GenerationConfig config;
    config.temperature = temperature;
    config.top_p = top_p;
    config.top_k = top_k;
    config.max_tokens = max_tokens;

    struct CallbackContext {
        JNIEnv* env;
        jobject sink;
        jmethodID on_token;
        std::atomic<bool>* cancelled;
    };

    CallbackContext ctx{env, sink_ref, on_token, &handle->cancelled};

    const bool ok = engine->generate_stream(
        tokens, config,
        [](int /*token*/, const char* piece, void* user_data) -> bool {
            auto* context = static_cast<CallbackContext*>(user_data);
            if (context->cancelled->load()) return false;
            if (piece == nullptr) return true;

            jstring text = context->env->NewStringUTF(piece);
            if (text == nullptr) {
                // Invalid/partial UTF-8 from the detokenizer: skip this piece.
                context->env->ExceptionClear();
                return true;
            }
            context->env->CallVoidMethod(context->sink, context->on_token, text);
            context->env->DeleteLocalRef(text);

            if (context->env->ExceptionCheck()) {
                context->env->ExceptionDescribe();
                context->env->ExceptionClear();
                return false;
            }
            return true;
        },
        &ctx);

    env->DeleteGlobalRef(sink_ref);
    env->DeleteLocalRef(sink_class);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_mtiny_chat_MtinyNative_nativeCancel(JNIEnv*, jclass, jlong id) {
    auto handle = lookup_handle(id);
    if (handle != nullptr) handle->cancelled = true;
}

JNIEXPORT jstring JNICALL
Java_com_mtiny_chat_MtinyNative_nativeVersion(JNIEnv* env, jclass) {
    const mtiny::Version v = mtiny::version();
    char buffer[64];
    snprintf(buffer, sizeof(buffer), "%d.%d.%d", v.major, v.minor, v.patch);
    return env->NewStringUTF(buffer);
}

}  // extern "C"
