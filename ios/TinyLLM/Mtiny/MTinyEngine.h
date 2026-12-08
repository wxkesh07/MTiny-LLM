#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Errors surfaced by the engine bridge (load failure, unavailable backend).
extern NSErrorDomain const MTinyEngineErrorDomain;

typedef NS_ENUM(NSInteger, MTinyBackend) {
    MTinyBackendCPU = 0,
    MTinyBackendMetal = 1,
    MTinyBackendVulkan = 2,
};

/// Sampling knobs mirrored from mtiny::GenerationConfig.
@interface MTinySamplingParams : NSObject
@property (nonatomic) float temperature;
@property (nonatomic) float topP;
@property (nonatomic) NSInteger topK;
@property (nonatomic) NSInteger maxTokens;
@end

/// Objective-C wrapper around mtiny::InferenceEngine (core/include/mtiny/api.h).
/// Generation runs on a private serial queue and streams pieces back on the main queue.
@interface MTinyEngine : NSObject

@property (nonatomic, readonly) BOOL isLoaded;
@property (nonatomic, readonly, copy, nullable) NSString *loadedModelName;

- (BOOL)loadModelAtPath:(NSString *)path
              maxSeqLen:(NSInteger)maxSeqLen
                backend:(MTinyBackend)backend
                  error:(NSError *_Nullable *_Nullable)error;

- (BOOL)generatePrompt:(NSString *)prompt
                params:(MTinySamplingParams *)params
               onToken:(void (^)(NSString *piece))onToken
            completion:(void (^)(NSInteger tokenCount, NSTimeInterval elapsed, NSError *_Nullable error))completion;

- (void)cancel;
- (void)shutdown;

+ (NSString *)engineVersion;

@end

NS_ASSUME_NONNULL_END
