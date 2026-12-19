#pragma once

#include "historical_iou_tracker.h"
#include <vector>
#include <string>

namespace qwerty {

enum class AnomalyType {
    None = 0,
    SuddenBraking = 1,
    ErraticSwerve = 2,
    ZoneIntrusion = 3,
    CriticalTTC = 4,
    StationaryHazard = 5,
    CarCollision = 6
};

struct Anomaly {
    int track_id{0};
    int secondary_track_id{0}; // Other vehicle involved (for car-to-car collisions)
    int class_id{0};
    AnomalyType type{AnomalyType::None};
    float severity{0.0f}; // 0.0 to 1.0
    float metric_value{0.0f};
    std::string type_name;
    std::string message;
    BoundingBox bbox;
    Point3D location_3d;
    int frame_id{0};
};

struct ZonePolygon {
    std::string name;
    std::vector<std::pair<float, float>> points_normalized; // normalized (x, y) [0, 1]
    bool is_restricted{true};
};

struct AnomalyDetectorConfig {
    float max_braking_deceleration{4.5f}; // m/s^2
    float max_swerve_angle_deg{38.0f};     // max allowable deviation from trajectory heading
    float min_swerve_speed{1.2f};          // minimum speed (m/s) to trigger swerve check
    float critical_ttc_seconds{2.2f};      // Time to collision threshold in seconds
    int stationary_frame_threshold{40};    // frames stationary after high speed
    float stationary_speed_thresh{0.3f};   // m/s considered stopped
    float min_stability_to_alert{0.35f};   // historical tracker stability filter to reject false alarms
    float fps{30.0f};                      // source frame rate
};

class AnomalyDetector {
public:
    explicit AnomalyDetector(const AnomalyDetectorConfig& config = AnomalyDetectorConfig());
    ~AnomalyDetector() = default;

    void add_restricted_zone(const ZonePolygon& zone);
    void clear_zones();

    // Analyze active tracks and generate detected anomalies
    std::vector<Anomaly> analyze(const std::vector<Track>& tracks, int frame_id, float frame_width, float frame_height);

    const AnomalyDetectorConfig& config() const { return config_; }
    void set_config(const AnomalyDetectorConfig& config) { config_ = config; }

    static std::string anomaly_type_to_string(AnomalyType type);

private:
    AnomalyDetectorConfig config_;
    std::vector<ZonePolygon> restricted_zones_;

    bool is_point_in_polygon(float px, float py, const std::vector<std::pair<float, float>>& poly) const;
    float compute_heading_deviation(const Track& track) const;
};

} // namespace qwerty
