#pragma once
#include <opencv2/imgproc.hpp>

namespace v5 {
// A camera cut during an empty stretch invalidates the rotating tile phase.
// Permit one new cold scan, rate-limited even if exposure keeps oscillating.
class SearchBudget {
    cv::Mat last;
    int cooldown = 0;
public:
    bool restart(const cv::Mat& image, bool local, int misses) {
        if (cooldown>0) --cooldown;
        if (local) {
            last.release();
            return false;
        }
        cv::Mat small;
        cv::resize(image, small, {64,32}, 0, 0, cv::INTER_AREA);
        bool cut = misses>=3 && !cooldown && !last.empty() &&
            cv::norm(small,last,cv::NORM_L1) > 32.*small.total()*small.channels();
        last = small;
        if (cut) cooldown=12;
        return cut;
    }
};
}
