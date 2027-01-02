#include "disk_detector.h"

#include "slam_operations.h"

namespace feature_detector {

DiskDetector::DiskDetector() {
    options().onnx.kModelFileNameWithPath = "../../Feature_Detector/onnx_models/disk.onnx";
    options().kMinResponse = 0.0f;
}

bool DiskDetector::DetectGoodFeaturesWithDescriptor(const GrayImage &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors,
                                                   std::vector<float> *scores) {
    RgbImage rgb;
    if (image.data() && image.rows() > 0 && image.cols() > 0) {
        const Eigen::Index pixels = static_cast<Eigen::Index>(image.rows()) * image.cols();
        rgb_buffer_ = Eigen::Map<const MatImg>(image.data(), pixels, 1).replicate(1, 3);
        rgb.SetImage(rgb_buffer_.data(), image.rows(), image.cols());
    }
    return DetectGoodFeaturesWithDescriptor(rgb, features, descriptors, scores);
}

bool DiskDetector::SetInput(const RgbImage &image) {
    return runtime_.SetInput("input", image);
}

bool DiskDetector::ProcessOutput(const RgbImage &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors,
                                 std::vector<float> *scores) {
    Heatmaps maps;
    RETURN_FALSE_IF_FALSE(GetHeatmaps(image.rows(), image.cols(), 1, maps));
    selector_.SelectGoodFeatures(options(), maps.scores.front(), features, scores);

    descriptors.resize(features.size());
    for (size_t i = 0; i < features.size(); ++i) {
        SampleBilinear(maps.descriptors, features[i].x(), features[i].y(), descriptors[i]);
    }
    return true;
}

}  // namespace feature_detector
