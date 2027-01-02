#ifndef _XFEAT_DETECTOR_H_
#define _XFEAT_DETECTOR_H_

#include "nn_feature_point_detector.h"

namespace feature_detector {

class XFeatDetector final: public NNFeaturePointDetector<XFeatDescriptorType> {

public:
    XFeatDetector();

private:
    bool SetInput(const GrayImage &image) override;
    bool ProcessOutput(const GrayImage &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors, std::vector<float> *scores) override;
    void SampleBicubic(const OnnxRuntime::Output<float> &maps, float x, float y, DescriptorType &descriptor) const;

    static constexpr int32_t kInputAlignment = 32;
    static constexpr int32_t kDescriptorStride = 8;
};

}  // namespace feature_detector

#endif  // end of _XFEAT_DETECTOR_H_
