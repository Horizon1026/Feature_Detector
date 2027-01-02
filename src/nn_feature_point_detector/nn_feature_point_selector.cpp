#include "nn_feature_point_selector.h"

#include "slam_operations.h"

#include "algorithm"
#include "cmath"

namespace feature_detector {

void NNFeaturePointSelector::SelectGoodFeatures(const Options &options, int32_t rows, int32_t cols, const Eigen::Ref<const MatImgF> &heatmap,
                                               std::vector<Vec2> &features, std::vector<float> *scores) {
    if (scores) {
        scores->clear();
    }
    RETURN_IF(heatmap.size() == 0 || rows <= 0 || cols <= 0);
    const float scale_x = static_cast<float>(cols) / heatmap.cols();
    const float scale_y = static_cast<float>(rows) / heatmap.rows();
    if (scores) {
        // Read existing points at the nearest heatmap pixel, including subpixel tracks.
        for (const auto &uv: features) {
            const int32_t x = std::clamp<int32_t>(std::round(uv.x() / scale_x), 0, heatmap.cols() - 1);
            const int32_t y = std::clamp<int32_t>(std::round(uv.y() / scale_y), 0, heatmap.rows() - 1);
            scores->push_back(heatmap(y, x));
        }
    }
    RETURN_IF(options.kMaxNumberOfDetectedFeatures <= 0 || features.size() >= static_cast<size_t>(options.kMaxNumberOfDetectedFeatures));
    candidates_.clear();
    for (int32_t row = 0; row < heatmap.rows(); ++row) {
        for (int32_t col = 0; col < heatmap.cols(); ++col) {
            const float response = heatmap(row, col);
            if (response > options.kMinResponse) {
                candidates_.push_back({Vec2(col * scale_x, row * scale_y), response});
            }
        }
    }
    const auto &selected = SelectGoodFeatures(options, rows, cols, candidates_, features);
    if (scores) {
        for (const size_t i: selected) {
            scores->push_back(candidates_[i].response);
        }
    }
}

const std::vector<size_t> &NNFeaturePointSelector::SelectGoodFeatures(const Options &options, int32_t rows, int32_t cols,
                                                                    const std::vector<Candidate> &candidates, std::vector<Vec2> &features) {
    indices_.clear();
    RETURN_VALUE_IF(options.kMaxNumberOfDetectedFeatures <= 0 || options.kInvalidBoundary < 0 || options.kMinFeatureDistance < 0, indices_);
    const size_t limit = options.kMaxNumberOfDetectedFeatures;
    RETURN_VALUE_IF(features.size() >= limit || candidates.empty() || rows <= 0 || cols <= 0, indices_);

    const int32_t radius = std::min(options.kMinFeatureDistance, std::max(rows, cols));
    const auto Suppress = [&](int32_t row, int32_t col) {
        const int32_t top = std::max(0, row - radius);
        const int32_t left = std::max(0, col - radius);
        const int32_t bottom = std::min(rows, row + radius + 1);
        const int32_t right = std::min(cols, col + radius + 1);
        if (top < bottom && left < right) {
            mask_.block(top, left, bottom - top, right - left).setZero();
        }
    };
    mask_.setOnes(rows, cols);
    for (const auto &uv: features) {
        Suppress(uv.y(), uv.x());
    }

    const int32_t border = options.kInvalidBoundary;
    for (size_t i = 0; i < candidates.size(); ++i) {
        CONTINUE_IF(!std::isfinite(candidates[i].response) || !(candidates[i].response > options.kMinResponse));
        const auto &uv = candidates[i].pixel_uv;
        CONTINUE_IF(!uv.allFinite() || uv.x() < border || uv.y() < border || uv.x() >= cols - border || uv.y() >= rows - border);
        CONTINUE_IF(!mask_(static_cast<int32_t>(uv.y()), static_cast<int32_t>(uv.x())));
        indices_.push_back(i);
    }
    std::sort(indices_.begin(), indices_.end(), [&](size_t a, size_t b) {
        return candidates[a].response > candidates[b].response;
    });
    size_t selected = 0;
    for (const size_t index: indices_) {
        const Vec2 &uv = candidates[index].pixel_uv;
        const int32_t row = uv.y();
        const int32_t col = uv.x();
        CONTINUE_IF(!mask_(row, col));
        features.emplace_back(uv);
        indices_[selected++] = index;
        BREAK_IF(features.size() == limit);
        Suppress(row, col);
    }
    indices_.resize(selected);
    return indices_;
}

}  // namespace feature_detector
