#ifndef _NN_FEATURE_POINT_SELECTOR_H_
#define _NN_FEATURE_POINT_SELECTOR_H_

#include "basic_type.h"

#include "vector"

namespace feature_detector {

class NNFeaturePointSelector {

public:
    struct Options {
        int32_t kInvalidBoundary = 3;
        int32_t kMinFeatureDistance = 15;
        int32_t kMaxNumberOfDetectedFeatures = 240;
        float kMinResponse = 0.1f;
    };

    struct Candidate {
        Vec2 pixel_uv = Vec2::Zero();
        float response = 0.0f;
    };

    void SelectGoodFeatures(const Options &options, const Eigen::Ref<const MatImgF> &heatmap, std::vector<Vec2> &features,
                            std::vector<float> *scores = nullptr) {
        SelectGoodFeatures(options, heatmap.rows(), heatmap.cols(), heatmap, features, scores);
    }

    void SelectGoodFeatures(const Options &options, int32_t rows, int32_t cols, const Eigen::Ref<const MatImgF> &heatmap,
                            std::vector<Vec2> &features, std::vector<float> *scores = nullptr);

    // Indices of newly appended points refer to the original candidates and remain valid until the next selection.
    const std::vector<size_t> &SelectGoodFeatures(const Options &options, int32_t rows, int32_t cols, const std::vector<Candidate> &candidates,
                                                  std::vector<Vec2> &features);

private:
    MatImg mask_;
    std::vector<Candidate> candidates_;
    std::vector<size_t> indices_;
};

}  // namespace feature_detector

#endif  // end of _NN_FEATURE_POINT_SELECTOR_H_
