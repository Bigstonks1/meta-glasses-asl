#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// One ONNX model (input "x", output "logits") on the CPU, through ONNX Runtime's C++ API.
/// Objective-C so Swift can call it; the C++ stays in GSOrtClassifier.mm.
@interface GSOrtClassifier : NSObject

- (nullable instancetype)initWithModelPath:(NSString *)path error:(NSError **)error;

/// The logits for one input tensor of `shape`, given as a flat row-major list.
- (nullable NSArray<NSNumber *> *)runWithInput:(NSArray<NSNumber *> *)input
                                         shape:(NSArray<NSNumber *> *)shape
                                         error:(NSError **)error;

@end

NS_ASSUME_NONNULL_END
