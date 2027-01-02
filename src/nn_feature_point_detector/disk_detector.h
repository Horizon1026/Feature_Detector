#ifndef _DISK_DETECTOR_H_
#define _DISK_DETECTOR_H_

#include "nn_feature_point_detector.h"

namespace feature_detector {

class DiskDetector final: public NNFeaturePointDetector<DiskDescriptorType, RgbImage> {

public:
    DiskDetector();

    using NNFeaturePointDetector::DetectGoodFeaturesWithDescriptor;
    bool DetectGoodFeaturesWithDescriptor(const GrayImage &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors,
                                          std::vector<float> *scores = nullptr);

private:
    bool SetInput(const RgbImage &image) override;
    bool ProcessOutput(const RgbImage &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors, std::vector<float> *scores) override;

    MatImg rgb_buffer_;
};

}  // namespace feature_detector

#endif  // end of _DISK_DETECTOR_H_
