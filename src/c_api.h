#pragma once

#ifdef _WIN32
  #define QWERTY_EXPORT __declspec(dllexport)
#else
  #define QWERTY_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#pragma pack(push, 1)

struct C_BoundingBox {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int class_id;
};

struct C_Detection {
    C_BoundingBox bbox;
    float depth;
};

struct C_Point3D {
    float x;
    float y;
    float z;
};

struct C_TrackOutput {
    int id;
    int class_id;
    int status; // 0: Tentative, 1: Confirmed, 2: Coasting, 3: Terminated
    C_BoundingBox bbox;
    C_Point3D pos_3d;
    C_Point3D velocity_3d;
    C_Point3D acceleration_3d;
    int age;
    int hits;
    int hit_streak;
    int time_since_update;
    float stability_score;
    int history_count;
    C_Point3D history_pts[20]; // Recent trajectory points for fast visualization
};

struct C_AnomalyOutput {
    int track_id;
    int secondary_track_id; // Other vehicle ID in collisions
    int class_id;
    int type; // 1: SuddenBraking, 2: ErraticSwerve, 3: ZoneIntrusion, 4: CriticalTTC, 5: StationaryHazard, 6: CarCollision
    float severity;
    float metric_value;
    char type_name[32];
    char message[128];
    C_BoundingBox bbox;
    C_Point3D location_3d;
    int frame_id;
};

struct C_TrackerConfig {
    int max_age;
    int min_hits;
    float iou_threshold;
    float historical_decay;
    int history_window;
    float depth_weight;
    float max_depth_variance;
    float fx;
    float fy;
    float cx;
    float cy;
};

struct C_AnomalyConfig {
    float max_braking_deceleration;
    float max_swerve_angle_deg;
    float min_swerve_speed;
    float critical_ttc_seconds;
    int stationary_frame_threshold;
    float stationary_speed_thresh;
    float min_stability_to_alert;
};

#pragma pack(pop)

QWERTY_EXPORT void* qwerty_create_tracker(const C_TrackerConfig* config);
QWERTY_EXPORT void  qwerty_destroy_tracker(void* tracker);
QWERTY_EXPORT void  qwerty_reset_tracker(void* tracker);
QWERTY_EXPORT void  qwerty_set_camera(void* tracker, float fx, float fy, float cx, float cy, float fps);
QWERTY_EXPORT void  qwerty_set_detector_fps(void* detector, float fps);
QWERTY_EXPORT int   qwerty_update_tracker(
    void* tracker,
    const C_Detection* detections,
    int num_detections,
    int frame_id,
    C_TrackOutput* out_tracks,
    int max_out_tracks
);

QWERTY_EXPORT void* qwerty_create_detector(const C_AnomalyConfig* config);
QWERTY_EXPORT void  qwerty_destroy_detector(void* detector);
QWERTY_EXPORT void  qwerty_add_zone(void* detector, const char* name, const float* points_xy, int num_points, int is_restricted);
QWERTY_EXPORT void  qwerty_clear_zones(void* detector);
QWERTY_EXPORT int   qwerty_analyze(
    void* detector,
    void* tracker,
    int frame_id,
    float frame_width,
    float frame_height,
    C_AnomalyOutput* out_anomalies,
    int max_out_anomalies
);

#ifdef __cplusplus
}
#endif
