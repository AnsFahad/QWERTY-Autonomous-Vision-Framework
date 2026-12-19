#include "c_api.h"
#include "historical_iou_tracker.h"
#include "anomaly_detector.h"
#include <cstring>
#include <vector>

using namespace qwerty;

struct TrackerHandle {
    HistoricalIoUTracker tracker;
    std::vector<Track> last_tracks;
};

struct DetectorHandle {
    AnomalyDetector detector;
};

void* qwerty_create_tracker(const C_TrackerConfig* c_cfg) {
    TrackerConfig cfg;
    if (c_cfg) {
        cfg.max_age = c_cfg->max_age;
        cfg.min_hits = c_cfg->min_hits;
        cfg.iou_threshold = c_cfg->iou_threshold;
        cfg.historical_decay = c_cfg->historical_decay;
        cfg.history_window = static_cast<size_t>(c_cfg->history_window);
        cfg.depth_weight = c_cfg->depth_weight;
        cfg.max_depth_variance = c_cfg->max_depth_variance;
        cfg.fx = c_cfg->fx;
        cfg.fy = c_cfg->fy;
        cfg.cx = c_cfg->cx;
        cfg.cy = c_cfg->cy;
    }
    auto handle = new TrackerHandle{HistoricalIoUTracker(cfg), {}};
    return handle;
}

void qwerty_destroy_tracker(void* handle) {
    if (handle) {
        delete static_cast<TrackerHandle*>(handle);
    }
}

void qwerty_reset_tracker(void* handle) {
    if (handle) {
        auto th = static_cast<TrackerHandle*>(handle);
        th->tracker.reset();
        th->last_tracks.clear();
    }
}

void qwerty_set_camera(void* handle, float fx, float fy, float cx, float cy, float fps) {
    if (!handle) return;
    auto& tracker = static_cast<TrackerHandle*>(handle)->tracker;
    TrackerConfig cfg = tracker.config();
    cfg.fx = fx;
    cfg.fy = fy;
    cfg.cx = cx;
    cfg.cy = cy;
    if (fps > 0.0f) cfg.fps = fps;
    tracker.set_config(cfg);
}

void qwerty_set_detector_fps(void* handle, float fps) {
    if (!handle || fps <= 0.0f) return;
    auto& detector = static_cast<DetectorHandle*>(handle)->detector;
    AnomalyDetectorConfig cfg = detector.config();
    cfg.fps = fps;
    detector.set_config(cfg);
}

int qwerty_update_tracker(
    void* handle,
    const C_Detection* detections,
    int num_detections,
    int frame_id,
    C_TrackOutput* out_tracks,
    int max_out_tracks
) {
    if (!handle || (!detections && num_detections > 0) || !out_tracks) return 0;

    auto th = static_cast<TrackerHandle*>(handle);
    std::vector<Detection> cpp_dets;
    cpp_dets.reserve(num_detections);

    for (int i = 0; i < num_detections; ++i) {
        Detection d;
        d.bbox.x1 = detections[i].bbox.x1;
        d.bbox.y1 = detections[i].bbox.y1;
        d.bbox.x2 = detections[i].bbox.x2;
        d.bbox.y2 = detections[i].bbox.y2;
        d.bbox.score = detections[i].bbox.score;
        d.bbox.class_id = detections[i].bbox.class_id;
        d.depth = detections[i].depth;
        cpp_dets.push_back(d);
    }

    th->last_tracks = th->tracker.update(cpp_dets, frame_id);

    int count = static_cast<int>(std::min(static_cast<size_t>(max_out_tracks), th->last_tracks.size()));
    for (int i = 0; i < count; ++i) {
        const auto& t = th->last_tracks[i];
        auto& o = out_tracks[i];
        o.id = t.id;
        o.class_id = t.class_id;
        o.status = static_cast<int>(t.status);
        o.bbox = {t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2, t.bbox.score, t.bbox.class_id};
        o.pos_3d = {t.pos_3d.x, t.pos_3d.y, t.pos_3d.z};
        o.velocity_3d = {t.velocity_3d.x, t.velocity_3d.y, t.velocity_3d.z};
        o.acceleration_3d = {t.acceleration_3d.x, t.acceleration_3d.y, t.acceleration_3d.z};
        o.age = t.age;
        o.hits = t.hits;
        o.hit_streak = t.hit_streak;
        o.time_since_update = t.time_since_update;
        o.stability_score = t.stability_score;

        int hist_len = static_cast<int>(std::min(static_cast<size_t>(20), t.history.size()));
        o.history_count = hist_len;
        for (int h = 0; h < hist_len; ++h) {
            o.history_pts[h] = {t.history[h].pos_3d.x, t.history[h].pos_3d.y, t.history[h].pos_3d.z};
        }
    }

    return count;
}

void* qwerty_create_detector(const C_AnomalyConfig* c_cfg) {
    AnomalyDetectorConfig cfg;
    if (c_cfg) {
        cfg.max_braking_deceleration = c_cfg->max_braking_deceleration;
        cfg.max_swerve_angle_deg = c_cfg->max_swerve_angle_deg;
        cfg.min_swerve_speed = c_cfg->min_swerve_speed;
        cfg.critical_ttc_seconds = c_cfg->critical_ttc_seconds;
        cfg.stationary_frame_threshold = c_cfg->stationary_frame_threshold;
        cfg.stationary_speed_thresh = c_cfg->stationary_speed_thresh;
        cfg.min_stability_to_alert = c_cfg->min_stability_to_alert;
    }
    return new DetectorHandle{AnomalyDetector(cfg)};
}

void qwerty_destroy_detector(void* handle) {
    if (handle) {
        delete static_cast<DetectorHandle*>(handle);
    }
}

void qwerty_add_zone(void* handle, const char* name, const float* points_xy, int num_points, int is_restricted) {
    if (!handle || !points_xy || num_points < 3) return;
    auto dh = static_cast<DetectorHandle*>(handle);
    ZonePolygon zone;
    zone.name = name ? name : "CUSTOM_ZONE";
    zone.is_restricted = (is_restricted != 0);
    for (int i = 0; i < num_points; ++i) {
        zone.points_normalized.emplace_back(points_xy[i * 2], points_xy[i * 2 + 1]);
    }
    dh->detector.add_restricted_zone(zone);
}

void qwerty_clear_zones(void* handle) {
    if (handle) {
        static_cast<DetectorHandle*>(handle)->detector.clear_zones();
    }
}

int qwerty_analyze(
    void* d_handle,
    void* t_handle,
    int frame_id,
    float frame_width,
    float frame_height,
    C_AnomalyOutput* out_anomalies,
    int max_out_anomalies
) {
    if (!d_handle || !t_handle || !out_anomalies || max_out_anomalies <= 0) return 0;

    auto dh = static_cast<DetectorHandle*>(d_handle);
    auto th = static_cast<TrackerHandle*>(t_handle);

    auto anomalies = dh->detector.analyze(th->last_tracks, frame_id, frame_width, frame_height);

    int count = static_cast<int>(std::min(static_cast<size_t>(max_out_anomalies), anomalies.size()));
    for (int i = 0; i < count; ++i) {
        const auto& a = anomalies[i];
        auto& o = out_anomalies[i];
        o.track_id = a.track_id;
        o.secondary_track_id = a.secondary_track_id;
        o.class_id = a.class_id;
        o.type = static_cast<int>(a.type);
        o.severity = a.severity;
        o.metric_value = a.metric_value;
        std::strncpy(o.type_name, a.type_name.c_str(), sizeof(o.type_name) - 1);
        o.type_name[sizeof(o.type_name) - 1] = '\0';
        std::strncpy(o.message, a.message.c_str(), sizeof(o.message) - 1);
        o.message[sizeof(o.message) - 1] = '\0';
        o.bbox = {a.bbox.x1, a.bbox.y1, a.bbox.x2, a.bbox.y2, a.bbox.score, a.bbox.class_id};
        o.location_3d = {a.location_3d.x, a.location_3d.y, a.location_3d.z};
        o.frame_id = a.frame_id;
    }

    return count;
}
