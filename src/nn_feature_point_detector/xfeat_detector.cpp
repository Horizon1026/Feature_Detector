#include "xfeat_detector.h"

#include "slam_operations.h"

#include "cmath"

namespace feature_detector {

XFeatDetector::XFeatDetector() {
    options().onnx.kModelFileNameWithPath = "../../Feature_Detector/onnx_models/xfeat.onnx";
    options().kMinResponse = 0.05f;
    options().kMinFeatureDistance = 2;
}

bool XFeatDetector::SetInput(const GrayImage &image) {
    RETURN_FALSE_IF(image.rows() < kInputAlignment || image.cols() < kInputAlignment);
    return runtime_.SetInput("input", image);
}

bool XFeatDetector::ProcessOutput(const GrayImage &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors,
                                  std::vector<float> *scores) {
    const int32_t rows = image.rows() / kInputAlignment * kInputAlignment;
    const int32_t cols = image.cols() / kInputAlignment * kInputAlignment;
    Heatmaps maps;
    RETURN_FALSE_IF_FALSE(GetHeatmaps(rows, cols, kDescriptorStride, maps));
    selector_.SelectGoodFeatures(options(), image.rows(), image.cols(), maps.scores.front(), features, scores);

    // Undo image resizing and map XFeat's normalized coordinates onto the grid with align_corners=false.
    const float scale_x = static_cast<float>(cols) / image.cols() * maps.descriptors.front().cols() / (cols - 1);
    const float scale_y = static_cast<float>(rows) / image.rows() * maps.descriptors.front().rows() / (rows - 1);
    descriptors.resize(features.size());
    for (size_t i = 0; i < features.size(); ++i) {
        SampleBicubic(maps.descriptors, features[i].x() * scale_x - 0.5f, features[i].y() * scale_y - 0.5f, descriptors[i]);
    }
    return true;
}

void XFeatDetector::SampleBicubic(const OnnxRuntime::Output<float> &maps, float x, float y, DescriptorType &descriptor) const {
    // Match grid_sample's cubic convolution kernel and zero padding.
    const auto Weights = [](float t) {
        constexpr float a = -0.75f;
        const float u = 1.0f - t;
        return Vec4(a * t * u * u, ((a + 2) * t - (a + 3)) * t * t + 1, ((a + 2) * u - (a + 3)) * u * u + 1, a * u * t * t);
    };
    const int32_t x0 = std::floor(x);
    const int32_t y0 = std::floor(y);
    const Vec4 wx = Weights(x - x0);
    const Vec4 wy = Weights(y - y0);
    descriptor.setZero();
    for (int32_t i = 0; i < 4; ++i) {
        const int32_t row = y0 + i - 1;
        CONTINUE_IF(row < 0 || row >= maps.front().rows());
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t col = x0 + j - 1;
            CONTINUE_IF(col < 0 || col >= maps.front().cols());
            const float weight = wy[i] * wx[j];
            for (int32_t k = 0; k < descriptor.rows(); ++k) {
                descriptor[k] += weight * maps[k](row, col);
            }
        }
    }
    descriptor.normalize();
}

}  // namespace feature_detector
