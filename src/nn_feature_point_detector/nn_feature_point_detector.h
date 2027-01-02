#ifndef _NN_FEATURE_POINT_DETECTOR_H_
#define _NN_FEATURE_POINT_DETECTOR_H_

#include "nn_feature_point_selector.h"
#include "onnx_run_time.h"
#include "slam_log_reporter.h"
#include "slam_operations.h"

#include "algorithm"
#include "type_traits"

namespace feature_detector {

template <typename TDescriptor, typename TImage = GrayImage>
class NNFeaturePointDetector {

public:
    using DescriptorType = TDescriptor;
    using ImageType = TImage;

    struct Options: NNFeaturePointSelector::Options {
        OnnxRuntime::Options onnx;
        int32_t kMaxImageRows = 480;
        int32_t kMaxImageCols = 752;
    };

    virtual ~NNFeaturePointDetector() = default;

    bool Initialize() {
        RETURN_FALSE_IF(options_.kMaxImageRows <= 0 || options_.kMaxImageCols <= 0);
        RETURN_FALSE_IF_FALSE(runtime_.Initialize(options_.onnx));

        constexpr Eigen::Index kChannels = std::is_same_v<ImageType, RgbImage> ? 3 : 1;
        MatImg buffer = MatImg::Zero(options_.kMaxImageRows * kChannels, options_.kMaxImageCols);
        const ImageType image(buffer.data(), options_.kMaxImageRows, options_.kMaxImageCols);
        std::vector<Vec2> features;
        std::vector<DescriptorType> descriptors;
        return DetectGoodFeaturesWithDescriptor(image, features, descriptors);
    }

    bool DetectGoodFeaturesWithDescriptor(const ImageType &image, std::vector<Vec2> &all_pixel_uv, std::vector<DescriptorType> &descriptors,
                                          std::vector<float> *scores = nullptr) {
        descriptors.clear();
        if (scores) {
            scores->clear();
        }
        RETURN_FALSE_IF(image.data() == nullptr || image.rows() <= 0 || image.cols() <= 0);
        RETURN_FALSE_IF(options_.kInvalidBoundary < 0 || options_.kMinFeatureDistance < 0);
        RETURN_FALSE_IF(options_.kMaxNumberOfDetectedFeatures < 0);
        for (const auto &uv: all_pixel_uv) {
            RETURN_FALSE_IF(!uv.allFinite() || uv.x() < 0 || uv.y() < 0 || uv.x() >= image.cols() || uv.y() >= image.rows());
        }

        RETURN_FALSE_IF_FALSE(SetInput(image));
        RETURN_FALSE_IF_FALSE(runtime_.Inference());

        const size_t existing = all_pixel_uv.size();
        if (!ProcessOutput(image, all_pixel_uv, descriptors, scores) || descriptors.size() != all_pixel_uv.size() ||
            (scores && scores->size() != all_pixel_uv.size())) {
            all_pixel_uv.resize(existing);
            descriptors.clear();
            if (scores) {
                scores->clear();
            }
            return false;
        }
        return true;
    }

    Options &options() { return options_; }
    const Options &options() const { return options_; }

protected:
    struct Heatmaps {
        OnnxRuntime::Output<float> scores;
        OnnxRuntime::Output<float> descriptors;
    };

    bool GetHeatmaps(int32_t rows, int32_t cols, int32_t descriptor_stride, Heatmaps &maps) const {
        RETURN_FALSE_IF_FALSE(runtime_.GetOutput("scores", maps.scores));
        RETURN_FALSE_IF_FALSE(runtime_.GetOutput("descriptors", maps.descriptors));
        if (maps.scores.size() != 1 || maps.descriptors.size() != DescriptorType::RowsAtCompileTime ||
            maps.scores.front().rows() != rows || maps.scores.front().cols() != cols ||
            maps.descriptors.front().rows() * descriptor_stride != rows || maps.descriptors.front().cols() * descriptor_stride != cols) {
            ReportError("[NNFeaturePointDetector] Unexpected heatmap or descriptor shape in " << options_.onnx.kModelFileNameWithPath);
            return false;
        }
        return true;
    }

    static void SampleBilinear(const OnnxRuntime::Output<float> &maps, float x, float y, DescriptorType &descriptor) {
        const int32_t x0 = static_cast<int32_t>(x);
        const int32_t y0 = static_cast<int32_t>(y);
        const int32_t x1 = std::min<int32_t>(x0 + 1, maps.front().cols() - 1);
        const int32_t y1 = std::min<int32_t>(y0 + 1, maps.front().rows() - 1);
        const float dx = x - x0;
        const float dy = y - y0;
        for (int32_t j = 0; j < descriptor.rows(); ++j) {
            const auto &map = maps[j];
            descriptor(j) = (1 - dy) * ((1 - dx) * map(y0, x0) + dx * map(y0, x1)) + dy * ((1 - dx) * map(y1, x0) + dx * map(y1, x1));
        }
        descriptor.normalize();
    }

    OnnxRuntime runtime_;
    NNFeaturePointSelector selector_;

private:
    virtual bool SetInput(const ImageType &image) = 0;
    // Append new points without changing existing ones and return one descriptor per point.
    virtual bool ProcessOutput(const ImageType &image, std::vector<Vec2> &features, std::vector<DescriptorType> &descriptors,
                               std::vector<float> *scores) = 0;

    Options options_;
};

}  // namespace feature_detector

#endif  // end of _NN_FEATURE_POINT_DETECTOR_H_
