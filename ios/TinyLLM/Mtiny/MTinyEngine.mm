#import "MTinyEngine.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <utility>
#include <string>
#include <vector>

#include "mtiny/api.h"
#include "mtiny/context.h"

NSErrorDomain const MTinyEngineErrorDomain = @"com.mtiny.engine";

@implementation MTinySamplingParams

- (instancetype)init {
    if ((self = [super init])) {
        _temperature = 0.7f;
        _topP = 0.95f;
        _topK = 40;
        _maxTokens = 512;
    }
    return self;
}

@end

@implementation MTinyEngine {
    // Guarded by _mutex. Generation takes its own copy, so -shutdown and
    // -loadModel... can drop the reference at any point without freeing an
    // engine that a streaming call is still inside.
    std::shared_ptr<mtiny::InferenceEngine> _engine;
    std::mutex _mutex;
    std::atomic<bool> _cancelled;
    dispatch_queue_t _queue;
    NSString *_modelName;
}

- (instancetype)init {
    if ((self = [super init])) {
        _cancelled.store(false);
        _queue = dispatch_queue_create("com.mtiny.inference", DISPATCH_QUEUE_SERIAL);
    }
    return self;
}

- (void)dealloc {
    [self shutdown];
}

+ (NSString *)engineVersion {
    const mtiny::Version version = mtiny::version();
    return [NSString stringWithFormat:@"%d.%d.%d", version.major, version.minor, version.patch];
}

- (BOOL)isLoaded {
    std::lock_guard<std::mutex> lock(_mutex);
    return _engine != nullptr && _engine->is_initialized();
}

- (NSString *)loadedModelName {
    return _modelName;
}

- (BOOL)loadModelAtPath:(NSString *)path
              maxSeqLen:(NSInteger)maxSeqLen
                backend:(MTinyBackend)backend
                  error:(NSError **)error {
    [self shutdown];

    const char *utf8Path = path.UTF8String;
    if (utf8Path == nullptr) {
        if (error != NULL) {
            *error = [NSError errorWithDomain:MTinyEngineErrorDomain
                                         code:1
                                     userInfo:@{NSLocalizedDescriptionKey: @"The model path is not valid."}];
        }
        return NO;
    }

    auto engine = std::make_shared<mtiny::InferenceEngine>();

    mtiny::InferenceConfig config;
    config.backend = (backend == MTinyBackendMetal) ? mtiny::BackendType::METAL
                                                    : mtiny::BackendType::CPU;
    config.model_path = std::string(utf8Path);
    config.max_seq_len = (int)maxSeqLen;
    config.max_batch = 1;
    config.use_mmap = true;

    if (!engine->init(config)) {
        if (error != NULL) {
            *error = [NSError errorWithDomain:MTinyEngineErrorDomain
                                         code:2
                                     userInfo:@{
                                         NSLocalizedDescriptionKey:
                                             @"The engine could not start. No compute backend is available on this platform yet."
                                     }];
        }
        return NO;
    }

    _modelName = path.lastPathComponent;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _engine = engine;
    }
    return YES;
}

- (BOOL)generatePrompt:(NSString *)prompt
                params:(MTinySamplingParams *)params
               onToken:(void (^)(NSString *piece))onToken
            completion:(void (^)(NSInteger, NSTimeInterval, NSError *_Nullable))completion {
    std::shared_ptr<mtiny::InferenceEngine> engine;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        engine = _engine;
    }

    if (engine == nullptr || !engine->is_initialized()) {
        completion(0, 0, [NSError errorWithDomain:MTinyEngineErrorDomain
                                             code:3
                                         userInfo:@{NSLocalizedDescriptionKey: @"No model is loaded."}]);
        return NO;
    }

    const char *utf8Prompt = prompt.UTF8String;
    const std::string promptText = utf8Prompt != nullptr ? utf8Prompt : "";
    if (promptText.empty()) {
        completion(0, 0, [NSError errorWithDomain:MTinyEngineErrorDomain
                                             code:4
                                         userInfo:@{NSLocalizedDescriptionKey: @"The prompt is empty."}]);
        return NO;
    }

    mtiny::GenerationConfig config;
    config.temperature = params.temperature;
    config.top_p = params.topP;
    config.top_k = (int)params.topK;
    config.max_tokens = (int)params.maxTokens;

    _cancelled.store(false);

    // `engine` is captured by value into the blocks below, which keeps the
    // engine and the object itself alive until generation finishes, even if the
    // caller shuts down or deallocs in the meantime.
    dispatch_async(_queue, ^{
        std::vector<int> tokens = engine->tokenize(promptText, true);
        if (tokens.empty()) {
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(0, 0, [NSError errorWithDomain:MTinyEngineErrorDomain
                                                     code:5
                                                 userInfo:@{NSLocalizedDescriptionKey: @"The prompt produced no tokens."}]);
            });
            return;
        }

        const NSDate *startedAt = [NSDate date];
        NSInteger produced = 0;
        std::atomic<bool> *cancelled = &self->_cancelled;

        const bool ok = engine->generate_stream(
            tokens, config,
            [&](int /*token*/, const char *piece, void * /*user_data*/) -> bool {
                if (cancelled->load()) return false;
                if (piece == nullptr) return true;

                NSString *text = [NSString stringWithUTF8String:piece];
                if (text == nil) return true;

                produced += 1;
                dispatch_async(dispatch_get_main_queue(), ^{
                    onToken(text);
                });
                return true;
            },
            nullptr);

        const NSTimeInterval elapsed = -[startedAt timeIntervalSinceNow];
        const bool wasCancelled = cancelled->load();
        const NSInteger count = produced;

        dispatch_async(dispatch_get_main_queue(), ^{
            if (ok || wasCancelled) {
                completion(count, elapsed, nil);
            } else {
                completion(count, elapsed, [NSError errorWithDomain:MTinyEngineErrorDomain
                                                                code:6
                                                            userInfo:@{
                                                                NSLocalizedDescriptionKey:
                                                                    @"Generation stopped before producing a token."
                                                            }]);
            }
        });
    });

    return YES;
}

- (void)cancel {
    _cancelled.store(true);
}

- (void)shutdown {
    // Stop any in-flight loop first, then drop our reference. A generation that
    // is already running keeps the engine alive through its own shared_ptr, and
    // ~InferenceEngine() (which calls shutdown()) runs on the thread that
    // releases the last reference - never underneath a streaming call.
    _cancelled.store(true);

    std::shared_ptr<mtiny::InferenceEngine> released;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        released = std::move(_engine);
        _engine.reset();
    }
    _modelName = nil;
    // `released` is destroyed here (or is a no-op if a generation still holds it).
}

@end
