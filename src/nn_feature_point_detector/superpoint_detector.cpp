#include "superpoint_detector.h"

#include "slam_operations.h"

#include "algorithm"

namespace feature_detector {

SuperPointDetector::SuperPointDetector() {
    options().onnx.kModelFileNameWithPath = "../../Feature_Detector/onnx_models/superpoint.onnx";
}

bool SuperPointDetector::SetInput(const GrayImage &image) {
    RETURN_FALSE_IF(image.rows() < kDescriptorStride || image.cols() < kDescriptorStride);
    return runtime_.SetInput("input", image);
}

bool SuperPointDetector::ProcessOutput(const GrayImage &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors,
                                       std::vector<float> *scores) {
    const int32_t rows = image.rows() / kDescriptorStride * kDescriptorStride;
    const int32_t cols = image.cols() / kDescriptorStride * kDescriptorStride;
    Heatmaps maps;
    RETURN_FALSE_IF_FALSE(GetHeatmaps(rows, cols, kDescriptorStride, maps));
    selector_.SelectGoodFeatures(options(), maps.scores.front(), features, scores);
    ExtractDescriptors(maps.descriptors, features, descriptors);
    return true;
}

void SuperPointDetector::ExtractDescriptors(const OnnxRuntime::Output<float> &maps, const std::vector<Vec2> &features,
                                          std::vector<DescriptorType> &descriptors) const {
    const int32_t rows = maps.front().rows();
    const int32_t cols = maps.front().cols();
    // Align SuperPoint's stride-8 cell centers to the descriptor grid before bilinear interpolation.
    const auto GridCoordinate = [](float pixel, int32_t size) {
        const float scale = (size - 1) / (size * kDescriptorStride - kDescriptorStride * 0.5f - 0.5f);
        return std::clamp((pixel - kDescriptorStride * 0.5f + 0.5f) * scale, 0.0f, static_cast<float>(size - 1));
    };
    descriptors.resize(features.size());
    for (size_t i = 0; i < features.size(); ++i) {
        const float x = GridCoordinate(features[i].x(), cols);
        const float y = GridCoordinate(features[i].y(), rows);
        SampleBilinear(maps, x, y, descriptors[i]);
    }
}

}  // namespace feature_detector
