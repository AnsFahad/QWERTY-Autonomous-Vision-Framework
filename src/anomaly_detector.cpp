#include "anomaly_detector.h"
#include <cmath>
#include <sstream>
#include <iomanip>

namespace qwerty {

AnomalyDetector::AnomalyDetector(const AnomalyDetectorConfig& config)
    : config_(config) {
}

void AnomalyDetector::add_restricted_zone(const ZonePolygon& zone) {
    restricted_zones_.push_back(zone);
}

void AnomalyDetector::clear_zones() {
    restricted_zones_.clear();
}

std::string AnomalyDetector::anomaly_type_to_string(AnomalyType type) {
    switch (type) {
        case AnomalyType::SuddenBraking: return "SUDDEN_BRAKING";
        case AnomalyType::ErraticSwerve: return "ERRATIC_SWERVE";
        case AnomalyType::ZoneIntrusion: return "ZONE_INTRUSION";
        case AnomalyType::CriticalTTC: return "CRITICAL_TTC_HAZARD";
        case AnomalyType::StationaryHazard: return "STATIONARY_HAZARD";
        case AnomalyType::CarCollision: return "CAR_COLLISION";
        default: return "NONE";
    }
}

bool AnomalyDetector::is_point_in_polygon(float px, float py, const std::vector<std::pair<float, float>>& poly) const {
    if (poly.size() < 3) return false;
    bool inside = false;
    size_t j = poly.size() - 1;
    for (size_t i = 0; i < poly.size(); ++i) {
        float xi = poly[i].first, yi = poly[i].second;
        float xj = poly[j].first, yj = poly[j].second;
        if (((yi > py) != (yj > py)) &&
            (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-7f) + xi)) {
            inside = !inside;
        }
        j = i;
    }
    return inside;
}

float AnomalyDetector::compute_heading_deviation(const Track& track) const {
    if (track.history.size() < 10) return 0.0f;

    // Historical baseline corridor heading: vector from frame -9 to frame -3
    float base_dx = track.history[3].pos_3d.x - track.history[9].pos_3d.x;
    float base_dz = track.history[3].pos_3d.z - track.history[9].pos_3d.z;
    float base_mag = std::sqrt(base_dx * base_dx + base_dz * base_dz);

    // Current motion heading from smoothed velocity vector
    float curr_dx = track.velocity_3d.x;
    float curr_dz = track.velocity_3d.z;
    float curr_mag = std::sqrt(curr_dx * curr_dx + curr_dz * curr_dz);

    if (base_mag < 0.5f || curr_mag < 0.5f) return 0.0f;

    float dot = (base_dx * curr_dx + base_dz * curr_dz) / (base_mag * curr_mag);
    dot = clamp_value(dot, -1.0f, 1.0f);
    float angle_rad = std::acos(dot);
    return angle_rad * 180.0f / 3.1415926535f;
}

std::vector<Anomaly> AnomalyDetector::analyze(
    const std::vector<Track>& tracks,
    int frame_id,
    float frame_width,
    float frame_height) {

    std::vector<Anomaly> anomalies;

    for (const auto& track : tracks) {
        // Suppress false anomalies from unstable or non-confirmed tracks
        // (Historical IoU tracking stability gating)
        if (track.status != TrackStatus::Confirmed || track.stability_score < config_.min_stability_to_alert) {
            continue;
        }

        float speed_3d = std::sqrt(
            track.velocity_3d.x * track.velocity_3d.x +
            track.velocity_3d.y * track.velocity_3d.y +
            track.velocity_3d.z * track.velocity_3d.z
        );

        // 1. Critical Time-To-Collision (TTC) Check (Approaching ego vehicle/camera)
        // If v_z < -0.8 m/s (approaching) and depth > 0
        if (track.velocity_3d.z < -0.8f && track.pos_3d.z > 0.5f) {
            float ttc = track.pos_3d.z / (-track.velocity_3d.z);
            if (ttc < config_.critical_ttc_seconds) {
                Anomaly anom;
                anom.track_id = track.id;
                anom.class_id = track.class_id;
                anom.type = AnomalyType::CriticalTTC;
                anom.type_name = anomaly_type_to_string(anom.type);
                anom.metric_value = ttc;
                anom.severity = clamp_value(1.0f - (ttc / config_.critical_ttc_seconds), 0.5f, 1.0f);
                anom.bbox = track.bbox;
                anom.location_3d = track.pos_3d;
                anom.frame_id = frame_id;

                std::ostringstream ss;
                ss << "Critical TTC Alert: " << std::fixed << std::setprecision(2)
                   << ttc << "s at range " << track.pos_3d.z << "m (closure: "
                   << std::abs(track.velocity_3d.z) << "m/s)";
                anom.message = ss.str();
                anomalies.push_back(anom);
            }
        }

        // 2. Kinematic Sudden Braking / Emergency Stop Check
        // Significant negative acceleration opposing velocity vector
        if (track.history.size() >= 5 && speed_3d > 1.2f) {
            float v_dot_a = track.velocity_3d.x * track.acceleration_3d.x +
                            track.velocity_3d.y * track.acceleration_3d.y +
                            track.velocity_3d.z * track.acceleration_3d.z;
            float decel = -v_dot_a / speed_3d;
            if (decel > config_.max_braking_deceleration) {
                Anomaly anom;
                anom.track_id = track.id;
                anom.class_id = track.class_id;
                anom.type = AnomalyType::SuddenBraking;
                anom.type_name = anomaly_type_to_string(anom.type);
                anom.metric_value = decel;
                anom.severity = clamp_value(decel / (config_.max_braking_deceleration * 2.0f), 0.4f, 1.0f);
                anom.bbox = track.bbox;
                anom.location_3d = track.pos_3d;
                anom.frame_id = frame_id;

                std::ostringstream ss;
                ss << "Severe Deceleration: " << std::fixed << std::setprecision(2)
                   << decel << " m/s^2 at range " << track.pos_3d.z << "m";
                anom.message = ss.str();
                anomalies.push_back(anom);
            }
        }

        // 3. Erratic Swerving / Heading Deviation Check
        if (speed_3d > config_.min_swerve_speed) {
            float dev_deg = compute_heading_deviation(track);
            if (dev_deg > config_.max_swerve_angle_deg) {
                Anomaly anom;
                anom.track_id = track.id;
                anom.class_id = track.class_id;
                anom.type = AnomalyType::ErraticSwerve;
                anom.type_name = anomaly_type_to_string(anom.type);
                anom.metric_value = dev_deg;
                anom.severity = clamp_value(dev_deg / 90.0f, 0.4f, 1.0f);
                anom.bbox = track.bbox;
                anom.location_3d = track.pos_3d;
                anom.frame_id = frame_id;

                std::ostringstream ss;
                ss << "Erratic Swerve: " << std::fixed << std::setprecision(1)
                   << dev_deg << " deg trajectory shift at " << speed_3d << " m/s";
                anom.message = ss.str();
                anomalies.push_back(anom);
            }
        }

        // 4. Restricted Zone Intrusion Check
        if (frame_width > 0.0f && frame_height > 0.0f) {
            float norm_x = track.bbox.center_x() / frame_width;
            float norm_y = track.bbox.y2 / frame_height; // Foot / ground point of box

            for (const auto& zone : restricted_zones_) {
                if (zone.is_restricted && is_point_in_polygon(norm_x, norm_y, zone.points_normalized)) {
                    Anomaly anom;
                    anom.track_id = track.id;
                    anom.class_id = track.class_id;
                    anom.type = AnomalyType::ZoneIntrusion;
                    anom.type_name = anomaly_type_to_string(anom.type);
                    anom.metric_value = track.pos_3d.z;
                    anom.severity = 0.85f;
                    anom.bbox = track.bbox;
                    anom.location_3d = track.pos_3d;
                    anom.frame_id = frame_id;

                    std::ostringstream ss;
                    ss << "Restricted Zone Intrusion: inside [" << zone.name
                       << "] at range " << std::fixed << std::setprecision(1)
                       << track.pos_3d.z << "m";
                    anom.message = ss.str();
                    anomalies.push_back(anom);
                    break;
                }
            }
        }

        // 5. Stationary Hazard in Active Pathway
        if (track.age > config_.stationary_frame_threshold && speed_3d < config_.stationary_speed_thresh) {
            // Check if track had prior motion (peak historical speed > 1.8 m/s)
            bool had_high_speed = false;
            for (size_t k = 1; k < track.history.size(); ++k) {
                float h_dx = track.history[k - 1].pos_3d.x - track.history[k].pos_3d.x;
                float h_dz = track.history[k - 1].pos_3d.z - track.history[k].pos_3d.z;
                float h_dist = std::sqrt(h_dx * h_dx + h_dz * h_dz);
                if (h_dist * config_.fps > 1.8f) {
                    had_high_speed = true;
                    break;
                }
            }

            if (had_high_speed && track.time_since_update == 0) {
                Anomaly anom;
                anom.track_id = track.id;
                anom.class_id = track.class_id;
                anom.type = AnomalyType::StationaryHazard;
                anom.type_name = anomaly_type_to_string(anom.type);
                anom.metric_value = static_cast<float>(track.age);
                anom.severity = 0.70f;
                anom.bbox = track.bbox;
                anom.location_3d = track.pos_3d;
                anom.frame_id = frame_id;

                std::ostringstream ss;
                ss << "Stationary Vehicle/Obstacle in pathway for " << track.age
                   << " frames at " << std::fixed << std::setprecision(1)
                   << track.pos_3d.z << "m";
                anom.message = ss.str();
                anomalies.push_back(anom);
            }
        }
    }

    // 6. Car-to-Car Collision Detection (Pairwise inter-vehicle analysis)
    for (size_t i = 0; i < tracks.size(); ++i) {
        const auto& tA = tracks[i];
        if (tA.status != TrackStatus::Confirmed) continue;

        for (size_t j = i + 1; j < tracks.size(); ++j) {
            const auto& tB = tracks[j];
            if (tB.status != TrackStatus::Confirmed) continue;

            float iou_2d = HistoricalIoUTracker::compute_iou(tA.bbox, tB.bbox);
            float depth_delta = std::abs(tA.pos_3d.z - tB.pos_3d.z);

            // Compute 3D Euclidean distance between bounding centers
            float dx = tA.pos_3d.x - tB.pos_3d.x;
            float dy = tA.pos_3d.y - tB.pos_3d.y;
            float dz = tA.pos_3d.z - tB.pos_3d.z;
            float dist_3d = std::sqrt(dx * dx + dy * dy + dz * dz);

            // Filter duplicate detections of the same physical vehicle
            if (iou_2d > 0.85f && dist_3d < 1.0f) continue;

            // Physical collision requires genuine bounding interpenetration and depth match
            bool contact = (iou_2d > 0.20f && depth_delta < 2.0f);

            if (contact) {
                float rvx = tA.velocity_3d.x - tB.velocity_3d.x;
                float rvy = tA.velocity_3d.y - tB.velocity_3d.y;
                float rvz = tA.velocity_3d.z - tB.velocity_3d.z;
                float rel_speed = std::sqrt(rvx * rvx + rvy * rvy + rvz * rvz);

                float accA = std::sqrt(tA.acceleration_3d.x * tA.acceleration_3d.x + tA.acceleration_3d.y * tA.acceleration_3d.y + tA.acceleration_3d.z * tA.acceleration_3d.z);
                float accB = std::sqrt(tB.acceleration_3d.x * tB.acceleration_3d.x + tB.acceleration_3d.y * tB.acceleration_3d.y + tB.acceleration_3d.z * tB.acceleration_3d.z);

                // Real vehicular crash requires substantial closing speed AND impact deceleration / heavy crumple
                bool is_crash = (rel_speed > 3.0f && (accA > 4.5f || accB > 4.5f)) || (iou_2d > 0.40f && rel_speed > 2.5f);

                if (is_crash) {
                    Anomaly anom;
                    anom.track_id = tA.id;
                    anom.secondary_track_id = tB.id;
                    anom.class_id = tA.class_id;
                    anom.type = AnomalyType::CarCollision;
                    anom.type_name = anomaly_type_to_string(anom.type);
                    anom.metric_value = rel_speed * 3.6f; // km/h
                    anom.severity = clamp_value(0.65f + (rel_speed / 12.0f), 0.65f, 1.0f);

                    anom.bbox.x1 = std::min(tA.bbox.x1, tB.bbox.x1);
                    anom.bbox.y1 = std::min(tA.bbox.y1, tB.bbox.y1);
                    anom.bbox.x2 = std::max(tA.bbox.x2, tB.bbox.x2);
                    anom.bbox.y2 = std::max(tA.bbox.y2, tB.bbox.y2);
                    anom.bbox.score = std::max(tA.bbox.score, tB.bbox.score);
                    anom.bbox.class_id = tA.class_id;

                    anom.location_3d.x = (tA.pos_3d.x + tB.pos_3d.x) * 0.5f;
                    anom.location_3d.y = (tA.pos_3d.y + tB.pos_3d.y) * 0.5f;
                    anom.location_3d.z = (tA.pos_3d.z + tB.pos_3d.z) * 0.5f;
                    anom.frame_id = frame_id;

                    std::ostringstream ss;
                    ss << "COLLISION: Car #" << tA.id << " <-> Car #" << tB.id
                       << " (Speed: " << std::fixed << std::setprecision(1) << (rel_speed * 3.6f)
                       << " km/h at " << anom.location_3d.z << "m)";
                    anom.message = ss.str();
                    anomalies.push_back(anom);
                }
            }
        }
    }

    return anomalies;
}

} // namespace qwerty
