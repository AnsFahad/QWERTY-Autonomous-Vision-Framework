#pragma once

#include <vector>
#include <deque>
#include <cmath>
#include <algorithm>
#include <memory>
#include <string>

namespace qwerty {

// std::clamp is missing from older MinGW toolchains
inline float clamp_value(float v, float lo, float hi) {
    return std::max(lo, std::min(v, hi));
}

struct BoundingBox {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int class_id;

    float area() const {
        float w = std::max(0.0f, x2 - x1);
        float h = std::max(0.0f, y2 - y1);
        return w * h;
    }

    float center_x() const { return (x1 + x2) * 0.5f; }
    float center_y() const { return (y1 + y2) * 0.5f; }
    float width() const { return std::max(0.0f, x2 - x1); }
    float height() const { return std::max(0.0f, y2 - y1); }
};

struct Point3D {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f}; // Metric depth in meters
};

struct Detection {
    BoundingBox bbox;
    float depth{0.0f}; // Metric depth estimated from depth network
};

enum class TrackStatus {
    Tentative,
    Confirmed,
    Coasting, // Momentarily occluded / missing detection, relying on historical prediction
    Terminated
};

struct HistoricalState {
    BoundingBox bbox;
    Point3D pos_3d;
    float depth{0.0f};
    int frame_id{0};
};

struct Track {
    int id{-1};
    int class_id{0};
    TrackStatus status{TrackStatus::Tentative};
    
    BoundingBox bbox;
    Point3D pos_3d;
    Point3D velocity_3d;
    Point3D acceleration_3d;
    
    int age{0};
    int hits{0};
    int hit_streak{0};
    int time_since_update{0};
    
    // Historical state buffer for multi-temporal IoU and stability smoothing
    std::deque<HistoricalState> history;
    size_t max_history_size{20};

    float stability_score{1.0f}; // Running stability confidence [0, 1]
};

struct TrackerConfig {
    int max_age{15};                   // Max frames to coast before termination
    int min_hits{3};                   // Hits required to confirm track
    float iou_threshold{0.30f};        // Minimum IoU for association
    float historical_decay{0.88f};     // Exponential decay for historical states
    size_t history_window{15};         // Window length for historical IoU checks
    float depth_weight{0.25f};         // Weight for depth consistency in association
    float max_depth_variance{3.5f};    // Max allowable depth delta in meters
    
    // Camera intrinsics for 2D->3D unprojection
    float fx{700.0f};
    float fy{700.0f};
    float cx{320.0f};
    float cy{240.0f};

    float fps{30.0f};                  // Source frame rate (sets the kinematics time step)
};

class HistoricalIoUTracker {
public:
    explicit HistoricalIoUTracker(const TrackerConfig& config = TrackerConfig());
    ~HistoricalIoUTracker() = default;

    // Reset tracker state
    void reset();

    // Main update step: updates tracks given detections and current frame ID
    std::vector<Track> update(const std::vector<Detection>& detections, int frame_id);

    // Compute standard IoU between two boxes
    static float compute_iou(const BoundingBox& a, const BoundingBox& b);

    // Compute Historical IoU between a track's historical states and a candidate box
    float compute_historical_iou(const Track& track, const BoundingBox& det_box) const;

    // Unproject 2D box center + depth to 3D camera coordinates (X, Y, Z in meters)
    Point3D unproject_to_3d(float u, float v, float depth) const;

    // Configuration getter/setter
    const TrackerConfig& config() const { return config_; }
    void set_config(const TrackerConfig& config) { config_ = config; }

private:
    TrackerConfig config_;
    int next_track_id_{1};
    std::vector<Track> tracks_;

    void update_track_kinematics(Track& track, const Point3D& new_pos, float dt);
    void update_stability_score(Track& track);
};

} // namespace qwerty
