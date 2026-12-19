#include "historical_iou_tracker.h"
#include <cmath>
#include <limits>
#include <algorithm>

namespace qwerty {

HistoricalIoUTracker::HistoricalIoUTracker(const TrackerConfig& config)
    : config_(config), next_track_id_(1) {}

void HistoricalIoUTracker::reset() {
    tracks_.clear();
    next_track_id_ = 1;
}

float HistoricalIoUTracker::compute_iou(const BoundingBox& a, const BoundingBox& b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);

    float inter_w = std::max(0.0f, x2 - x1);
    float inter_h = std::max(0.0f, y2 - y1);
    float inter_area = inter_w * inter_h;

    float area_a = a.area();
    float area_b = b.area();
    float union_area = area_a + area_b - inter_area;

    if (union_area <= 1e-6f) return 0.0f;
    return inter_area / union_area;
}

float HistoricalIoUTracker::compute_historical_iou(const Track& track, const BoundingBox& det_box) const {
    if (track.history.empty()) {
        return compute_iou(track.bbox, det_box);
    }

    float max_score = 0.0f;
    float decay = 1.0f;
    size_t count = std::min(track.history.size(), config_.history_window);

    // Scan backwards from newest (index 0) to oldest historical state
    for (size_t k = 0; k < count; ++k) {
        float iou = compute_iou(track.history[k].bbox, det_box);
        float decayed_score = decay * iou;
        if (decayed_score > max_score) {
            max_score = decayed_score;
        }
        decay *= config_.historical_decay;
    }

    // Motion-compensated state prediction when coasting
    if (track.time_since_update > 0 && track.pos_3d.z > 0.1f) {
        float elapsed = static_cast<float>(track.time_since_update) / config_.fps;
        float shift_px_x = (track.velocity_3d.x * config_.fx / track.pos_3d.z) * elapsed;
        float shift_px_y = (track.velocity_3d.y * config_.fy / track.pos_3d.z) * elapsed;
        BoundingBox pred_box = track.bbox;
        pred_box.x1 += shift_px_x;
        pred_box.x2 += shift_px_x;
        pred_box.y1 += shift_px_y;
        pred_box.y2 += shift_px_y;
        float pred_iou = compute_iou(pred_box, det_box);
        if (pred_iou > max_score) {
            max_score = pred_iou;
        }
    }

    return max_score;
}

Point3D HistoricalIoUTracker::unproject_to_3d(float u, float v, float depth) const {
    Point3D p;
    p.z = std::max(0.1f, depth);
    p.x = (u - config_.cx) * p.z / config_.fx;
    p.y = (v - config_.cy) * p.z / config_.fy;
    return p;
}

void HistoricalIoUTracker::update_track_kinematics(Track& track, const Point3D& new_pos, float dt) {
    if (dt <= 1e-4f) dt = 1.0f / config_.fps;

    Point3D inst_vel;
    inst_vel.x = (new_pos.x - track.pos_3d.x) / dt;
    inst_vel.y = (new_pos.y - track.pos_3d.y) / dt;
    inst_vel.z = (new_pos.z - track.pos_3d.z) / dt;

    // For brand-new track acquiring initial motion, initialize velocity directly
    if (track.hits <= 1) {
        track.velocity_3d = inst_vel;
        track.acceleration_3d = {0.0f, 0.0f, 0.0f};
        track.pos_3d = new_pos;
        return;
    }

    // Exponential smoothing for velocity
    const float alpha_v = 0.65f;
    Point3D smoothed_vel;
    smoothed_vel.x = alpha_v * track.velocity_3d.x + (1.0f - alpha_v) * inst_vel.x;
    smoothed_vel.y = alpha_v * track.velocity_3d.y + (1.0f - alpha_v) * inst_vel.y;
    smoothed_vel.z = alpha_v * track.velocity_3d.z + (1.0f - alpha_v) * inst_vel.z;

    // Acceleration from smoothed velocity change
    Point3D inst_accel;
    inst_accel.x = (smoothed_vel.x - track.velocity_3d.x) / dt;
    inst_accel.y = (smoothed_vel.y - track.velocity_3d.y) / dt;
    inst_accel.z = (smoothed_vel.z - track.velocity_3d.z) / dt;

    const float alpha_a = 0.70f;
    track.acceleration_3d.x = alpha_a * track.acceleration_3d.x + (1.0f - alpha_a) * inst_accel.x;
    track.acceleration_3d.y = alpha_a * track.acceleration_3d.y + (1.0f - alpha_a) * inst_accel.y;
    track.acceleration_3d.z = alpha_a * track.acceleration_3d.z + (1.0f - alpha_a) * inst_accel.z;

    track.velocity_3d = smoothed_vel;
    track.pos_3d = new_pos;
}

void HistoricalIoUTracker::update_stability_score(Track& track) {
    // Stability score indicates reliability: high hits, low missed frames, consistent trajectory
    float hit_ratio = static_cast<float>(track.hits) / std::max(1, track.age);
    float coast_penalty = std::max(0.0f, 1.0f - (track.time_since_update * 0.2f));
    
    // Check trajectory smoothness (jitter penalty)
    float jitter_penalty = 1.0f;
    if (track.history.size() >= 3) {
        float var_x = std::abs(track.acceleration_3d.x);
        float var_y = std::abs(track.acceleration_3d.y);
        float var_z = std::abs(track.acceleration_3d.z);
        float total_acc = std::sqrt(var_x * var_x + var_y * var_y + var_z * var_z);
        jitter_penalty = std::exp(-total_acc * 0.05f);
    }

    track.stability_score = 0.4f * hit_ratio + 0.3f * coast_penalty + 0.3f * jitter_penalty;
    track.stability_score = clamp_value(track.stability_score, 0.0f, 1.0f);
}

std::vector<Track> HistoricalIoUTracker::update(const std::vector<Detection>& detections, int frame_id) {
    const float dt = 1.0f / config_.fps;

    // Age existing tracks
    for (auto& track : tracks_) {
        track.age++;
        track.time_since_update++;
    }

    size_t num_tracks = tracks_.size();
    size_t num_dets = detections.size();

    std::vector<int> match_track_to_det(num_tracks, -1);
    std::vector<int> match_det_to_track(num_dets, -1);

    if (num_tracks > 0 && num_dets > 0) {
        // Construct Cost/Affinity matrix using Historical IoU and Depth Similarity
        struct MatchCandidate {
            size_t track_idx;
            size_t det_idx;
            float score;
        };

        std::vector<MatchCandidate> candidates;
        candidates.reserve(num_tracks * num_dets);

        for (size_t t = 0; t < num_tracks; ++t) {
            const auto& track = tracks_[t];
            for (size_t d = 0; d < num_dets; ++d) {
                const auto& det = detections[d];

                // Class consistency check: prior to spatial association
                if (track.class_id != det.bbox.class_id) {
                    continue;
                }

                // Historical IoU state match
                float hist_iou = compute_historical_iou(track, det.bbox);
                if (hist_iou < config_.iou_threshold) {
                    continue;
                }

                // 3D Depth consistency check
                float depth_score = 1.0f;
                if (track.pos_3d.z > 0.01f && det.depth > 0.01f) {
                    float depth_diff = std::abs(track.pos_3d.z - det.depth);
                    if (depth_diff > config_.max_depth_variance) {
                        // Depth jump is physically implausible for 1-frame/coasting delta
                        continue;
                    }
                    depth_score = std::exp(-depth_diff / 1.5f);
                }

                // Combined association score
                float combined_score = (1.0f - config_.depth_weight) * hist_iou +
                                       config_.depth_weight * depth_score;

                candidates.push_back({t, d, combined_score});
            }
        }

        // Greedy matching by descending association score
        std::sort(candidates.begin(), candidates.end(), [](const MatchCandidate& a, const MatchCandidate& b) {
            return a.score > b.score;
        });

        for (const auto& c : candidates) {
            if (match_track_to_det[c.track_idx] == -1 && match_det_to_track[c.det_idx] == -1) {
                match_track_to_det[c.track_idx] = static_cast<int>(c.det_idx);
                match_det_to_track[c.det_idx] = static_cast<int>(c.track_idx);
            }
        }
    }

    // Update matched tracks
    for (size_t t = 0; t < num_tracks; ++t) {
        int det_idx = match_track_to_det[t];
        if (det_idx >= 0) {
            auto& track = tracks_[t];
            const auto& det = detections[det_idx];

            Point3D new_pos = unproject_to_3d(det.bbox.center_x(), det.bbox.center_y(), det.depth);
            float elapsed_dt = std::max(dt, static_cast<float>(track.time_since_update) * dt);
            update_track_kinematics(track, new_pos, elapsed_dt);

            track.bbox = det.bbox;
            track.hits++;
            track.hit_streak++;
            track.time_since_update = 0;

            if (track.status == TrackStatus::Tentative && track.hits >= config_.min_hits) {
                track.status = TrackStatus::Confirmed;
            } else if (track.status == TrackStatus::Coasting) {
                track.status = TrackStatus::Confirmed;
            }

            // Push to historical state buffer (front = newest)
            HistoricalState state;
            state.bbox = det.bbox;
            state.pos_3d = new_pos;
            state.depth = det.depth;
            state.frame_id = frame_id;
            track.history.push_front(state);
            while (track.history.size() > track.max_history_size) {
                track.history.pop_back();
            }

            update_stability_score(track);
        } else {
            // Track was not matched: transition to Coasting
            auto& track = tracks_[t];
            track.hit_streak = 0;
            if (track.status == TrackStatus::Confirmed) {
                track.status = TrackStatus::Coasting;
            }
            update_stability_score(track);
        }
    }

    // Initialize new tracks for unmatched detections
    for (size_t d = 0; d < num_dets; ++d) {
        if (match_det_to_track[d] == -1) {
            const auto& det = detections[d];
            Track new_track;
            new_track.id = next_track_id_++;
            new_track.class_id = det.bbox.class_id;
            new_track.status = (config_.min_hits <= 1) ? TrackStatus::Confirmed : TrackStatus::Tentative;
            new_track.bbox = det.bbox;
            new_track.hits = 1;
            new_track.hit_streak = 1;
            new_track.age = 1;
            new_track.time_since_update = 0;
            new_track.pos_3d = unproject_to_3d(det.bbox.center_x(), det.bbox.center_y(), det.depth);
            new_track.velocity_3d = {0.0f, 0.0f, 0.0f};
            new_track.acceleration_3d = {0.0f, 0.0f, 0.0f};

            HistoricalState state;
            state.bbox = det.bbox;
            state.pos_3d = new_track.pos_3d;
            state.depth = det.depth;
            state.frame_id = frame_id;
            new_track.history.push_front(state);

            update_stability_score(new_track);
            tracks_.push_back(new_track);
        }
    }

    // Remove expired or dead tracks
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(), [this](const Track& t) {
            return t.time_since_update > config_.max_age;
        }),
        tracks_.end()
    );

    // Return active tracks (Confirmed or Coasting)
    std::vector<Track> active_tracks;
    active_tracks.reserve(tracks_.size());
    for (const auto& t : tracks_) {
        if (t.status == TrackStatus::Confirmed || t.status == TrackStatus::Coasting) {
            active_tracks.push_back(t);
        }
    }

    return active_tracks;
}

} // namespace qwerty
