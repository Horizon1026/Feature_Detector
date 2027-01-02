#ifndef _SUPERPOINT_DETECTOR_H_
#define _SUPERPOINT_DETECTOR_H_

#include "nn_feature_point_detector.h"

namespace feature_detector {

class SuperPointDetector final: public NNFeaturePointDetector<SuperpointDescriptorType> {

public:
    SuperPointDetector();

private:
    bool SetInput(const GrayImage &image) override;
    bool ProcessOutput(const GrayImage &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors, std::vector<float> *scores) override;
    void ExtractDescriptors(const OnnxRuntime::Output<float> &maps, const std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors) const;

    static constexpr int32_t kDescriptorStride = 8;
};

}  // namespace feature_detector

#endif  // end of _SUPERPOINT_DETECTOR_H_
