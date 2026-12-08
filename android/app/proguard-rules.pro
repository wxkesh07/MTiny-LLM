# Native methods are called through a fixed JNI surface.
-keepclasseswithmembernames class com.mtiny.chat.MtinyNative {
    native <methods>;
}
-keep class com.mtiny.chat.MtinyNative { *; }
-keep interface com.mtiny.chat.TokenSink { *; }
