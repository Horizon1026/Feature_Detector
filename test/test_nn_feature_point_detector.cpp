#include "disk_detector.h"
#include "superpoint_detector.h"
#include "xfeat_detector.h"

#include "basic_type.h"
#include "enable_stack_backward.h"
#include "image_painter.h"
#include "slam_log_reporter.h"
#include "slam_memory.h"
#include "slam_operations.h"
#include "tick_tock.h"
#include "visualizor_2d.h"

using namespace slam_utility;
using namespace slam_visualizor;
using namespace feature_detector;
using namespace image_painter;

bool TestSparseSelection() {
    NNFeaturePointSelector selector;
    NNFeaturePointSelector::Options options;
    options.kMinFeatureDistance = 2;
    options.kMaxNumberOfDetectedFeatures = 3;
    const std::vector<NNFeaturePointSelector::Candidate> candidates = {
        {Vec2(5, 6), 0.9f}, {Vec2(20, 20), 0.5f}, {Vec2(10, 10), 0.4f}, {Vec2(11.5f, 11), 0.8f}, {Vec2(1, 4), 1.0f}};
    std::vector<Vec2> features {Vec2(5, 5)};
    const auto &indices = selector.SelectGoodFeatures(options, 32, 32, candidates, features);
    RETURN_FALSE_IF(indices.size() != 2 || indices[0] != 3 || indices[1] != 1);
    RETURN_FALSE_IF(features.size() != 3 || features[0] != Vec2(5, 5));
    RETURN_FALSE_IF(features[1] != candidates[3].pixel_uv || features[2] != candidates[1].pixel_uv);
    return selector.SelectGoodFeatures(options, 32, 32, candidates, features).empty();
}

bool TestHeatmapSelection() {
    NNFeaturePointSelector selector;
    NNFeaturePointSelector::Options options;
    options.kMinFeatureDistance = 2;
    MatImgF heatmap = MatImgF::Zero(16, 16);
    heatmap(4, 5) = 0.9f;
    heatmap(8, 10) = 0.6f;
    heatmap(9, 11) = 0.7f;
    std::vector<Vec2> features {Vec2(10.25f, 8.25f)};
    std::vector<float> scores;
    selector.SelectGoodFeatures(options, 32, 32, heatmap, features, &scores);
    RETURN_FALSE_IF(features.size() != 2 || features[1] != Vec2(22, 18));
    RETURN_FALSE_IF(scores.size() != 2 || scores[0] != 0.9f || scores[1] != 0.7f);
    options.kMaxNumberOfDetectedFeatures = 0;
    selector.SelectGoodFeatures(options, 32, 32, heatmap, features, &scores);
    return scores.size() == 2 && scores[0] == 0.9f && scores[1] == 0.7f;
}

void ShowImage(const GrayImage &image, const std::string &title, const std::vector<Vec2> &features) {
    uint8_t *buf = (uint8_t *)SlamMemory::Malloc(image.rows() * image.cols() * 3 * sizeof(uint8_t));
    RgbImage show_image(buf, image.rows(), image.cols(), true);
    ImagePainter::ConvertUint8ToRgb(image.data(), show_image.data(), image.rows() * image.cols());
    for (uint32_t i = 0; i < features.size(); ++i) {
        ImagePainter::DrawSolidCircle(show_image, static_cast<int32_t>(features[i].x()), static_cast<int32_t>(features[i].y()), 4, RgbColor::kCyan);
    }
    Visualizor2D::ShowImage(title, show_image);
}

template <typename Detector>
bool TestDetector(const std::string &name, const typename Detector::ImageType &image, const GrayImage &background, bool headless) {
    Detector detector;
    detector.options().kMaxNumberOfDetectedFeatures = 100;
    detector.options().kMaxImageRows = image.rows();
    detector.options().kMaxImageCols = image.cols();
    RETURN_FALSE_IF_FALSE(detector.Initialize());

    const Vec2 existing(15.25f, 15.75f);
    std::vector<Vec2> features {existing};
    std::vector<typename Detector::DescriptorType> descriptors;
    std::vector<float> scores;
    TickTock timer;
    RETURN_FALSE_IF_FALSE(detector.DetectGoodFeaturesWithDescriptor(image, features, descriptors, &scores));
    RETURN_FALSE_IF(features.empty() || features.front() != existing || descriptors.size() != features.size());
    RETURN_FALSE_IF(scores.size() != features.size());
    RETURN_FALSE_IF(features.size() > static_cast<size_t>(detector.options().kMaxNumberOfDetectedFeatures));
    ReportInfo(name << " detected " << features.size() - 1 << " new features in " << timer.TockTickInMillisecond() << " ms.");
    for (size_t i = 0; i < features.size(); ++i) {
        const auto &uv = features[i];
        RETURN_FALSE_IF(!uv.allFinite() || uv.x() < 0 || uv.y() < 0 || uv.x() >= image.cols() || uv.y() >= image.rows());
        RETURN_FALSE_IF(!descriptors[i].allFinite() || std::abs(descriptors[i].norm() - 1.0f) > 1e-4f);
        RETURN_FALSE_IF(!std::isfinite(scores[i]) || (i > 0 && scores[i] <= detector.options().kMinResponse));
        RETURN_FALSE_IF(i > 1 && scores[i] > scores[i - 1]);
        for (size_t j = 0; j < i; ++j) {
            const Pixel delta = uv.cast<int32_t>() - features[j].cast<int32_t>();
            RETURN_FALSE_IF(delta.cwiseAbs().maxCoeff() <= detector.options().kMinFeatureDistance);
        }
    }
    if (!headless) {
        ShowImage(background, name + " features", features);
        Visualizor2D::WaitKey(0);
    }
    return true;
}

int main(int argc, char **argv) {
    RETURN_VALUE_IF(!TestSparseSelection(), 1);
    RETURN_VALUE_IF(!TestHeatmapSelection(), 1);
    const bool headless = argc > 1 && std::string(argv[argc - 1]) == "--headless";
    const std::string image_path = argc > 1 && std::string(argv[1]) != "--headless" ? argv[1] : "../examples/image.png";
    GrayImage gray;
    RgbImage rgb;
    RETURN_VALUE_IF(!Visualizor2D::LoadImage(image_path, gray), 1);
    RETURN_VALUE_IF(!Visualizor2D::LoadImage(image_path, rgb), 1);
    RETURN_VALUE_IF(!TestDetector<SuperPointDetector>("SuperPoint", gray, gray, headless), 1);
    RETURN_VALUE_IF(!TestDetector<DiskDetector>("DISK", rgb, gray, headless), 1);
    RETURN_VALUE_IF(!TestDetector<XFeatDetector>("XFeat", gray, gray, headless), 1);
    return 0;
}
