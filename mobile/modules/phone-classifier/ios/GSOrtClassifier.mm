#import "GSOrtClassifier.h"

#include <memory>
#include <vector>

#include <onnxruntime/onnxruntime_cxx_api.h>

static NSError *GSOrtError(const std::exception &e) {
  NSString *what = [NSString stringWithUTF8String:e.what()] ?: @"ONNX Runtime error";
  return [NSError errorWithDomain:@"GSOrtClassifier" code:1 userInfo:@{NSLocalizedDescriptionKey : what}];
}

@implementation GSOrtClassifier {
  std::unique_ptr<Ort::Env> _env;
  std::unique_ptr<Ort::Session> _session;
}

- (nullable instancetype)initWithModelPath:(NSString *)path error:(NSError **)error {
  if ((self = [super init])) {
    try {
      _env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "GlassSign");
      Ort::SessionOptions options;
      _session = std::make_unique<Ort::Session>(*_env, path.fileSystemRepresentation, options);
    } catch (const std::exception &e) {
      if (error) *error = GSOrtError(e);
      return nil;
    }
  }
  return self;
}

- (nullable NSArray<NSNumber *> *)runWithInput:(NSArray<NSNumber *> *)input
                                         shape:(NSArray<NSNumber *> *)shape
                                         error:(NSError **)error {
  try {
    std::vector<float> data;
    data.reserve(input.count);
    for (NSNumber *v in input) data.push_back(v.floatValue);
    std::vector<int64_t> dims;
    for (NSNumber *d in shape) dims.push_back(d.longLongValue);

    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value x = Ort::Value::CreateTensor<float>(memory, data.data(), data.size(), dims.data(), dims.size());
    const char *inputNames[] = {"x"};
    const char *outputNames[] = {"logits"};
    std::vector<Ort::Value> outputs = _session->Run(Ort::RunOptions{nullptr}, inputNames, &x, 1, outputNames, 1);

    const float *logits = outputs[0].GetTensorData<float>();
    size_t n = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    NSMutableArray<NSNumber *> *out = [NSMutableArray arrayWithCapacity:n];
    for (size_t i = 0; i < n; i++) [out addObject:@(logits[i])];
    return out;
  } catch (const std::exception &e) {
    if (error) *error = GSOrtError(e);
    return nil;
  }
}

@end
