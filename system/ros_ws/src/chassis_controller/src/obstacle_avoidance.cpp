#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <cmath>
#include <vector>
#include <mutex>
#include <algorithm>
#include <limits>

class ObstacleAvoidance : public rclcpp::Node
{
public:
  ObstacleAvoidance()
  : Node("obstacle_avoidance")
  {
    // === 话题配置 ===
    this->declare_parameter<std::string>("scan_topic", "/scan");
    this->declare_parameter<std::string>("cmd_vel_input_topic", "/cmd_vel_cmd");
    this->declare_parameter<std::string>("cmd_vel_output_topic", "/cmd_vel");

    // === 代价地图参数 ===
    this->declare_parameter<double>("costmap_width", 4.0);
    this->declare_parameter<double>("costmap_height", 4.0);
    this->declare_parameter<double>("costmap_resolution", 0.05);
    this->declare_parameter<double>("inflation_radius", 0.35);
    this->declare_parameter<double>("robot_radius", 0.2);

    // === 障碍物检测参数 ===
    this->declare_parameter<double>("safety_distance", 0.3);
    this->declare_parameter<double>("detection_range", 2.0);
    this->declare_parameter<double>("detection_angle", M_PI / 3.0);
    this->declare_parameter<double>("stop_distance", 0.4);

    // === 主动避障参数 ===
    this->declare_parameter<bool>("use_active_avoidance", true);
    this->declare_parameter<int>("vx_samples", 5);
    this->declare_parameter<int>("vtheta_samples", 9);
    this->declare_parameter<double>("min_vel_x", -0.1);
    this->declare_parameter<double>("max_vel_x", 0.3);
    this->declare_parameter<double>("min_vel_theta", -0.5);
    this->declare_parameter<double>("max_vel_theta", 0.5);
    this->declare_parameter<double>("sim_time", 0.4);
    this->declare_parameter<double>("sim_granularity", 0.05);
    this->declare_parameter<double>("obstacle_weight", 1.0);
    this->declare_parameter<double>("heading_weight", 0.5);
    this->declare_parameter<double>("speed_weight", 0.3);
    this->declare_parameter<int>("obstacle_cost_threshold", 200);
    this->declare_parameter<double>("forward_check_angle", M_PI / 6.0);

    // === 横移避障参数 (麦克纳姆全向底盘) ===
    this->declare_parameter<int>("vy_samples", 5);
    this->declare_parameter<double>("min_vel_y", -0.2);
    this->declare_parameter<double>("max_vel_y", 0.2);
    this->declare_parameter<double>("lateral_weight", 0.1);
    this->declare_parameter<double>("max_lateral_distance", 0.8);
    this->declare_parameter<double>("min_lateral_clearance", 0.4);

    // === 控制参数 ===
    this->declare_parameter<double>("check_rate", 10.0);
    this->declare_parameter<bool>("enable_in_navigation", true);
    this->declare_parameter<bool>("enable_in_slam", true);
    this->declare_parameter<bool>("trigger_replan_on_obstacle", false);
    this->declare_parameter<std::string>("bt_navigator_action", "navigate_to_pose");

    // --- 读取参数 ---
    scan_topic_ = this->get_parameter("scan_topic").as_string();
    cmd_vel_input_topic_ = this->get_parameter("cmd_vel_input_topic").as_string();
    cmd_vel_output_topic_ = this->get_parameter("cmd_vel_output_topic").as_string();

    costmap_width_ = this->get_parameter("costmap_width").as_double();
    costmap_height_ = this->get_parameter("costmap_height").as_double();
    costmap_resolution_ = this->get_parameter("costmap_resolution").as_double();
    inflation_radius_ = this->get_parameter("inflation_radius").as_double();
    robot_radius_ = this->get_parameter("robot_radius").as_double();

    safety_distance_ = this->get_parameter("safety_distance").as_double();
    detection_range_ = this->get_parameter("detection_range").as_double();
    detection_angle_ = this->get_parameter("detection_angle").as_double();
    stop_distance_ = this->get_parameter("stop_distance").as_double();

    use_active_avoidance_ = this->get_parameter("use_active_avoidance").as_bool();
    vx_samples_ = this->get_parameter("vx_samples").as_int();
    vtheta_samples_ = this->get_parameter("vtheta_samples").as_int();
    min_vel_x_ = this->get_parameter("min_vel_x").as_double();
    max_vel_x_ = this->get_parameter("max_vel_x").as_double();
    min_vel_theta_ = this->get_parameter("min_vel_theta").as_double();
    max_vel_theta_ = this->get_parameter("max_vel_theta").as_double();
    sim_time_ = this->get_parameter("sim_time").as_double();
    sim_granularity_ = this->get_parameter("sim_granularity").as_double();
    obstacle_weight_ = this->get_parameter("obstacle_weight").as_double();
    heading_weight_ = this->get_parameter("heading_weight").as_double();
    speed_weight_ = this->get_parameter("speed_weight").as_double();
    obstacle_cost_threshold_ = this->get_parameter("obstacle_cost_threshold").as_int();
    forward_check_angle_ = this->get_parameter("forward_check_angle").as_double();

    vy_samples_ = this->get_parameter("vy_samples").as_int();
    min_vel_y_ = this->get_parameter("min_vel_y").as_double();
    max_vel_y_ = this->get_parameter("max_vel_y").as_double();
    lateral_weight_ = this->get_parameter("lateral_weight").as_double();
    max_lateral_distance_ = this->get_parameter("max_lateral_distance").as_double();
    min_lateral_clearance_ = this->get_parameter("min_lateral_clearance").as_double();

    double check_rate = this->get_parameter("check_rate").as_double();

    // --- 初始化代价地图 ---
    costmap_cells_x_ = static_cast<int>(costmap_width_ / costmap_resolution_);
    costmap_cells_y_ = static_cast<int>(costmap_height_ / costmap_resolution_);
    costmap_origin_x_ = -costmap_width_ / 2.0;
    costmap_origin_y_ = -costmap_height_ / 2.0;
    costmap_data_.resize(costmap_cells_x_ * costmap_cells_y_, 0);

    // --- 创建通信接口 ---
    scan_subscription_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      scan_topic_,
      rclcpp::SensorDataQoS(),
      std::bind(&ObstacleAvoidance::scan_callback, this, std::placeholders::_1)
    );

    cmd_vel_input_subscription_ = this->create_subscription<geometry_msgs::msg::Twist>(
      cmd_vel_input_topic_,
      rclcpp::QoS(10).best_effort(),
      std::bind(&ObstacleAvoidance::cmd_vel_callback, this, std::placeholders::_1)
    );

    cmd_vel_output_publisher_ = this->create_publisher<geometry_msgs::msg::Twist>(
      cmd_vel_output_topic_,
      rclcpp::QoS(10).best_effort()
    );

    costmap_pub_ = this->create_publisher<nav_msgs::msg::OccupancyGrid>(
      "/local_costmap", rclcpp::QoS(10).transient_local());

    control_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(static_cast<int>(1000.0 / check_rate)),
      std::bind(&ObstacleAvoidance::control_loop, this)
    );

    RCLCPP_INFO(this->get_logger(), "ObstacleAvoidance started (omni-directional)");
    RCLCPP_INFO(this->get_logger(), "  Costmap: %.1fx%.1fm, inflation=%.2fm, robot_r=%.2fm",
                costmap_width_, costmap_height_, inflation_radius_, robot_radius_);
    RCLCPP_INFO(this->get_logger(), "  Samples: vx=%d vy=%d vtheta=%d (total %d)",
                vx_samples_, vy_samples_, vtheta_samples_,
                vx_samples_ * vy_samples_ * vtheta_samples_);
    RCLCPP_INFO(this->get_logger(), "  360 costmap | Sim: %.1fs | threshold=%d | "
                "forward_fov=%.0f deg | emerg_fov=%.0f deg | lateral_clear=%.1fm",
                sim_time_, obstacle_cost_threshold_,
                forward_check_angle_ * 180.0 / M_PI,
                detection_angle_ * 180.0 / M_PI / 2.0,
                min_lateral_clearance_);
  }

private:
  enum AvoidState { NORMAL, LATERAL };

  // ─── 回调 ────────────────────────────────────────

  void scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(scan_mutex_);
    latest_scan_ = msg;
    last_scan_time_ = this->get_clock()->now();
  }

  void cmd_vel_callback(const geometry_msgs::msg::Twist::SharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    latest_cmd_vel_ = msg;
    last_cmd_vel_time_ = this->get_clock()->now();
  }

  // ─── 主控制循环 ──────────────────────────────────

  void control_loop()
  {
    sensor_msgs::msg::LaserScan::SharedPtr scan;
    {
      std::lock_guard<std::mutex> lock(scan_mutex_);
      if (latest_scan_ &&
          (this->get_clock()->now() - last_scan_time_).seconds() < 1.0) {
        scan = latest_scan_;
      }
    }
    if (!scan) return;

    update_costmap(*scan);
    publish_costmap();

    // ★ 急停检查永远第一优先级（LATERAL 状态下也执行）
    bool emergency = detect_emergency(*scan);

    // ── 状态: LATERAL — 正在横移避障 ──
    if (avoid_state_ == LATERAL) {
      control_lateral(*scan, emergency);
      return;
    }

    // ── 状态: NORMAL ──

    if (emergency) {
      // ★ 计算两侧"所需距离"和"可用空间"
      double left_need   = calculate_needed_lateral( 1.0);
      double right_need  = calculate_needed_lateral(-1.0);
      double left_avail  = check_lateral_clearance( 1.0);
      double right_avail = check_lateral_clearance(-1.0);

      bool left_ok  = (left_need  <= left_avail)  && (left_avail  >= min_lateral_clearance_);
      bool right_ok = (right_need <= right_avail) && (right_avail >= min_lateral_clearance_);

      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                           "EMERGENCY: need L=%.2fm/avail=%.2fm R=%.2fm/%.2fm | L=%s R=%s",
                           left_need, left_avail, right_need, right_avail,
                           left_ok ? "OK" : "NO", right_ok ? "OK" : "NO");

      // 第1优先级: 横移避开（需要≤可用 且 可用≥最小阈值）
      if (left_ok || right_ok) {
        // 选所需距离更小的一侧; 都OK时选need更小的
        if (left_ok && right_ok)
          lateral_direction_ = (left_need <= right_need) ? 1.0 : -1.0;
        else
          lateral_direction_ = left_ok ? 1.0 : -1.0;

        double need  = (lateral_direction_ > 0) ? left_need  : right_need;
        double avail = (lateral_direction_ > 0) ? left_avail : right_avail;
        // 动态上限 = 所需+余量，但不超过可用-余量，全局上限兜底
        lateral_limit_ = std::min(need + 0.05,
                          std::min(avail - 0.05, max_lateral_distance_));
        lateral_distance_ = 0.0;

        auto cmd = geometry_msgs::msg::Twist();
        cmd.linear.y = lateral_direction_ * max_vel_y_;
        RCLCPP_WARN(this->get_logger(),
                     "AVOID START: lateral %s (need=%.2fm avail=%.2fm limit=%.2fm vy=%.1f)",
                     lateral_direction_ > 0 ? "LEFT" : "RIGHT",
                     need, avail, lateral_limit_, cmd.linear.y);
        cmd_vel_output_publisher_->publish(cmd);
        return;
      }

      // 第2优先级: 旋转脱困（用最大角速度，检查更远的旋转路径）
      bool can_turn_left  = is_trajectory_safe(0.0, 0.0,  max_vel_theta_, M_PI);
      bool can_turn_right = is_trajectory_safe(0.0, 0.0, -max_vel_theta_, M_PI);

      if (can_turn_left || can_turn_right) {
        double dir = can_turn_left ? 1.0 : -1.0;
        if (can_turn_left && can_turn_right) dir = search_rotation_dir_;
        search_rotation_dir_ = dir;

        auto cmd = geometry_msgs::msg::Twist();
        cmd.angular.z = dir * max_vel_theta_;
        RCLCPP_WARN(this->get_logger(), "AVOID: rotating %.1f rad/s (max_theta=%.1f)",
                    cmd.angular.z, max_vel_theta_);
        cmd_vel_output_publisher_->publish(cmd);
        return;
      }

      // 第3优先级: blind rotate（用最大角速度）
      auto cmd = geometry_msgs::msg::Twist();
      cmd.angular.z = search_rotation_dir_ * max_vel_theta_;
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "AVOID: blind rotate %.1f rad/s", cmd.angular.z);
      cmd_vel_output_publisher_->publish(cmd);
      return;
    }

    // ── NORMAL + 无紧急 ──

    geometry_msgs::msg::Twist::SharedPtr cmd_vel;
    {
      std::lock_guard<std::mutex> lock(cmd_mutex_);
      if (latest_cmd_vel_ &&
          (this->get_clock()->now() - last_cmd_vel_time_).seconds() < 0.5) {
        cmd_vel = latest_cmd_vel_;
      }
    }
    if (!cmd_vel) return;

    if (!use_active_avoidance_) {
      if (detect_obstacle_in_cone(*scan)) publish_stop();
      else cmd_vel_output_publisher_->publish(*cmd_vel);
      return;
    }

    if (is_trajectory_safe(cmd_vel->linear.x, cmd_vel->linear.y, cmd_vel->angular.z)) {
      cmd_vel_output_publisher_->publish(*cmd_vel);
      return;
    }

    auto best_vel = find_best_velocity(*cmd_vel);
    cmd_vel_output_publisher_->publish(best_vel);
  }

  // ─── LATERAL 状态 (360° 代价地图检查横移安全) ────

  void control_lateral(const sensor_msgs::msg::LaserScan& /*scan*/, bool emergency)
  {
    double vy = lateral_direction_ * max_vel_y_;

    // ★ 第0优先级: 前方仍有紧贴障碍物 → 测量两侧实际空间
    if (emergency) {
      double curr_clearance = check_lateral_clearance(lateral_direction_);
      double other_clearance = check_lateral_clearance(-lateral_direction_);

      if (curr_clearance < min_lateral_clearance_ && other_clearance >= min_lateral_clearance_) {
        lateral_direction_ *= -1.0; vy = lateral_direction_ * max_vel_y_;
        double new_avail = check_lateral_clearance(lateral_direction_);
        lateral_limit_ = std::min(new_avail - 0.05, max_lateral_distance_);
        lateral_distance_ = 0.0;
        RCLCPP_WARN(this->get_logger(),
                     "AVOID: lateral blocked (%.2fm), switch to %s (avail=%.2fm limit=%.2fm)",
                     curr_clearance, lateral_direction_ > 0 ? "LEFT" : "RIGHT",
                     new_avail, lateral_limit_);
      } else if (curr_clearance < min_lateral_clearance_ && other_clearance < min_lateral_clearance_) {
        RCLCPP_WARN(this->get_logger(), "AVOID: both sides tight (L=%.2fm R=%.2fm), rotate", curr_clearance, other_clearance);
        avoid_state_ = NORMAL;
        auto cmd = geometry_msgs::msg::Twist();
        cmd.angular.z = search_rotation_dir_ * max_vel_theta_;
        cmd_vel_output_publisher_->publish(cmd);
        return;
      }
    }

    // 1. 横移路径安全? (360°代价地图全向检查)
    if (!is_trajectory_safe(0.0, vy, 0.0, M_PI)) {
      RCLCPP_WARN(this->get_logger(), "AVOID: lateral path blocked, stop");
      avoid_state_ = NORMAL;
      publish_stop();
      return;
    }

    // 2. 前方已通畅? (前向锥形检查)
    if (is_trajectory_safe(0.15, 0.0, 0.0)) {
      RCLCPP_INFO(this->get_logger(), "AVOID DONE: forward clear, back to NORMAL");
      avoid_state_ = NORMAL;
      auto cmd = geometry_msgs::msg::Twist();
      cmd.linear.x = max_vel_x_;
      cmd_vel_output_publisher_->publish(cmd);
      return;
    }

    // 3. 横移距离超限? (动态上限, 由障碍物位置和可用空间决定)
    lateral_distance_ += std::abs(vy) * 0.1;
    if (lateral_distance_ > lateral_limit_) {
      RCLCPP_WARN(this->get_logger(), "AVOID: dynamic limit %.2fm reached (max=%.1fm), rotate",
                  lateral_limit_, max_lateral_distance_);
      avoid_state_ = NORMAL;
      auto cmd = geometry_msgs::msg::Twist();
      cmd.angular.z = search_rotation_dir_ * max_vel_theta_;
      cmd_vel_output_publisher_->publish(cmd);
      return;
    }

    // 4. 继续横移
    auto cmd = geometry_msgs::msg::Twist();
    cmd.linear.y = vy;
    cmd_vel_output_publisher_->publish(cmd);
  }

  // ─── 代价地图 ────────────────────────────────────

  void update_costmap(const sensor_msgs::msg::LaserScan& scan)
  {
    std::fill(costmap_data_.begin(), costmap_data_.end(), FREE);

    for (size_t i = 0; i < scan.ranges.size(); i += 3) {
      double range = scan.ranges[i];
      if (!std::isfinite(range) || range < scan.range_min || range > scan.range_max)
        continue;

      double angle = scan.angle_min + i * scan.angle_increment;

      double lx = range * cos(angle);
      double ly = range * sin(angle);
      int mx, my;
      if (world_to_map(lx, ly, mx, my))
        costmap_data_[my * costmap_cells_x_ + mx] = OCCUPIED;
    }
    inflate_costmap();
  }

  bool world_to_map(double wx, double wy, int& mx, int& my) const
  {
    mx = static_cast<int>((wx - costmap_origin_x_) / costmap_resolution_);
    my = static_cast<int>((wy - costmap_origin_y_) / costmap_resolution_);
    return (mx >= 0 && mx < costmap_cells_x_ && my >= 0 && my < costmap_cells_y_);
  }

  uint8_t get_cost(double wx, double wy) const
  {
    int mx, my;
    if (!world_to_map(wx, wy, mx, my)) return UNKNOWN;
    return costmap_data_[my * costmap_cells_x_ + mx];
  }

  void inflate_costmap()
  {
    int ic = static_cast<int>(std::ceil(inflation_radius_ / costmap_resolution_));
    double i2 = inflation_radius_ * inflation_radius_;
    std::vector<uint8_t> orig = costmap_data_;

    for (int my = 0; my < costmap_cells_y_; ++my) {
      for (int mx = 0; mx < costmap_cells_x_; ++mx) {
        if (orig[my * costmap_cells_x_ + mx] != OCCUPIED) continue;
        for (int dy = -ic; dy <= ic; ++dy) {
          for (int dx = -ic; dx <= ic; ++dx) {
            int nx = mx + dx, ny = my + dy;
            if (nx < 0 || nx >= costmap_cells_x_ || ny < 0 || ny >= costmap_cells_y_)
              continue;
            double d2 = (dx*dx + dy*dy) * costmap_resolution_ * costmap_resolution_;
            if (d2 <= i2) {
              uint8_t& c = costmap_data_[ny * costmap_cells_x_ + nx];
              c = std::max(c, static_cast<uint8_t>(INSCRIBED));
            }
          }
        }
      }
    }
  }

  void publish_costmap()
  {
    auto msg = nav_msgs::msg::OccupancyGrid();
    msg.header.frame_id = "base_footprint";
    msg.header.stamp = this->get_clock()->now();
    msg.info.resolution = costmap_resolution_;
    msg.info.width = costmap_cells_x_;
    msg.info.height = costmap_cells_y_;
    msg.info.origin.position.x = costmap_origin_x_;
    msg.info.origin.position.y = costmap_origin_y_;
    msg.info.origin.position.z = 0.0;
    msg.info.origin.orientation.w = 1.0;
    msg.data.resize(costmap_data_.size());
    for (size_t i = 0; i < costmap_data_.size(); ++i) {
      switch (costmap_data_[i]) {
        case FREE:      msg.data[i] = 0;   break;
        case INSCRIBED: msg.data[i] = 90;  break;
        case OCCUPIED:  msg.data[i] = 100; break;
        default:        msg.data[i] = -1;  break;
      }
    }
    costmap_pub_->publish(msg);
  }

  // ─── 侧面空间测量 ────────────────────────────

  // 逐步增加横移距离，测量此方向最多能安全横移多远
  // vy_sign: +1=左, -1=右, 返回安全横移距离(米)
  double check_lateral_clearance(double vy_sign) const
  {
    double step = 0.08;
    double best = 0.0;
    for (double dist = step; dist <= max_lateral_distance_ + 0.2; dist += step) {
      double vy = (dist / sim_time_) * vy_sign;
      if (is_trajectory_safe(0.0, vy, 0.0, M_PI))
        best = dist;
      else
        break;
    }
    return best;
  }

  // 从激光扫描计算绕过前方障碍物所需的横移距离
  // vy_sign: +1=估算往左绕需要多少距离, -1=往右绕
  // 原理: 对前方锥形内每个障碍点，计算需要横移多少才能让它脱离forward_check_angle锥形
  double calculate_needed_lateral(double vy_sign) 
  {
    sensor_msgs::msg::LaserScan::SharedPtr scan;
    {
      std::lock_guard<std::mutex> lock(scan_mutex_);
      scan = latest_scan_;
    }
    if (!scan) return 0.0;

    double fov = forward_check_angle_;
    double max_needed = 0.0;
    double ha = detection_angle_ / 2.0;
    double check_dist = stop_distance_ + 0.3;

    for (size_t i = 0; i < scan->ranges.size(); ++i) {
      double r = scan->ranges[i];
      if (!std::isfinite(r) || r > check_dist) continue;
      double a = scan->angle_min + i * scan->angle_increment;
      if (std::abs(a) > ha) continue;

      double lx = r * cos(a);
      double ly = r * sin(a);
      // 要使此点脱离前向锥形(|atan2(ly_new, lx)| > fov)所需的横移距离
      double needed = (vy_sign > 0)
        ? (ly + lx * tan(fov))   // 往左移后障碍物应在右侧锥外
        : (lx * tan(fov) - ly);  // 往右移后障碍物应在左侧锥外
      if (needed > max_needed) max_needed = needed;
    }
    max_needed += robot_radius_ + 0.05;
    if (max_needed < 0.0) max_needed = 0.0;
    return max_needed;
  }

  // ─── 急停检测 ────────────────────────────────

  bool detect_emergency(const sensor_msgs::msg::LaserScan& scan) const
  {
    double ha = detection_angle_ / 2.0;
    for (size_t i = 0; i < scan.ranges.size(); ++i) {
      double a = scan.angle_min + i * scan.angle_increment;
      if (a < -ha || a > ha) continue;
      double r = scan.ranges[i];
      if (std::isfinite(r) && r >= scan.range_min && r <= scan.range_max && r <= stop_distance_)
        return true;
    }
    return false;
  }

  bool detect_obstacle_in_cone(const sensor_msgs::msg::LaserScan& scan) const
  {
    double ha = detection_angle_ / 2.0;
    for (size_t i = 0; i < scan.ranges.size(); ++i) {
      double a = scan.angle_min + i * scan.angle_increment;
      if (a < -ha || a > ha) continue;
      double r = scan.ranges[i];
      if (std::isfinite(r) && r >= scan.range_min &&
          r <= std::min(static_cast<double>(scan.range_max), detection_range_) &&
          r <= stop_distance_)
        return true;
    }
    return false;
  }

  // ─── 角度过滤辅助 ────────────────────────────────

  // check_fov >= M_PI means no filtering
  bool is_in_fov(double off_x, double off_y, double theta, double fov) const
  {
    if (fov >= M_PI - 0.01) return true;
    double dist = std::hypot(off_x, off_y);
    if (dist < 1e-6) return true;  // center point always checked
    double local_x =  off_x * cos(theta) + off_y * sin(theta);
    double local_y = -off_x * sin(theta) + off_y * cos(theta);
    return std::abs(std::atan2(local_y, local_x)) <= fov;
  }

  // ─── 轨迹安全检测 (全向运动学 + 角度过滤) ─────────

  // check_fov: -1 = use forward_check_angle_, >=0 = use that value
  bool is_trajectory_safe(double vx, double vy, double vtheta,
                          double check_fov = -1.0) const
  {
    double fov = (check_fov >= 0.0) ? check_fov : forward_check_angle_;
    int steps = static_cast<int>(sim_time_ / sim_granularity_);
    double x = 0.0, y = 0.0, theta = 0.0;
    for (int s = 0; s < steps; ++s) {
      double dx = (vx * cos(theta) - vy * sin(theta)) * sim_granularity_;
      double dy = (vx * sin(theta) + vy * cos(theta)) * sim_granularity_;
      x += dx; y += dy;
      theta += vtheta * sim_granularity_;

      double r = robot_radius_ + 0.05;
      // 9-point footprint with angle filtering
      if (get_cost(x, y)       >= obstacle_cost_threshold_) return false;  // center always checked

      if (is_in_fov( r,  0, theta, fov) && get_cost(x+r, y)   >= obstacle_cost_threshold_) return false;
      if (is_in_fov(-r,  0, theta, fov) && get_cost(x-r, y)   >= obstacle_cost_threshold_) return false;
      if (is_in_fov( 0,  r, theta, fov) && get_cost(x, y+r)   >= obstacle_cost_threshold_) return false;
      if (is_in_fov( 0, -r, theta, fov) && get_cost(x, y-r)   >= obstacle_cost_threshold_) return false;
      if (is_in_fov( r,  r, theta, fov) && get_cost(x+r, y+r) >= obstacle_cost_threshold_) return false;
      if (is_in_fov( r, -r, theta, fov) && get_cost(x+r, y-r) >= obstacle_cost_threshold_) return false;
      if (is_in_fov(-r,  r, theta, fov) && get_cost(x-r, y+r) >= obstacle_cost_threshold_) return false;
      if (is_in_fov(-r, -r, theta, fov) && get_cost(x-r, y-r) >= obstacle_cost_threshold_) return false;
    }
    return true;
  }

  // ─── 轨迹评分 (含角度过滤) ────────────────────────

  double score_trajectory(double vx, double vy, double vtheta,
                          double desired_vx, double desired_vtheta,
                          double check_fov = -1.0) const
  {
    double fov = (check_fov >= 0.0) ? check_fov : forward_check_angle_;
    int steps = static_cast<int>(sim_time_ / sim_granularity_);
    double x = 0.0, y = 0.0, theta = 0.0;
    double max_cost = 0.0;
    bool collision = false;

    for (int s = 0; s < steps; ++s) {
      double dx = (vx * cos(theta) - vy * sin(theta)) * sim_granularity_;
      double dy = (vx * sin(theta) + vy * cos(theta)) * sim_granularity_;
      x += dx; y += dy;
      theta += vtheta * sim_granularity_;

      double r = robot_radius_ + 0.05;
      // center always checked
      uint8_t c = get_cost(x, y);
      if (c >= obstacle_cost_threshold_) collision = true;
      max_cost = std::max(max_cost, static_cast<double>(c));

      // 8 surrounding points with angle filtering
      if (is_in_fov( r,  0, theta, fov)) { c = get_cost(x+r, y);   if (c >= obstacle_cost_threshold_) collision = true; max_cost = std::max(max_cost, static_cast<double>(c)); }
      if (is_in_fov(-r,  0, theta, fov)) { c = get_cost(x-r, y);   if (c >= obstacle_cost_threshold_) collision = true; max_cost = std::max(max_cost, static_cast<double>(c)); }
      if (is_in_fov( 0,  r, theta, fov)) { c = get_cost(x, y+r);   if (c >= obstacle_cost_threshold_) collision = true; max_cost = std::max(max_cost, static_cast<double>(c)); }
      if (is_in_fov( 0, -r, theta, fov)) { c = get_cost(x, y-r);   if (c >= obstacle_cost_threshold_) collision = true; max_cost = std::max(max_cost, static_cast<double>(c)); }
    }
    if (collision) return 1e9;

    return obstacle_weight_ * max_cost +
           heading_weight_ * std::abs(vtheta - desired_vtheta) * 100.0 +
           speed_weight_   * std::abs(vx - desired_vx) * 100.0 +
           lateral_weight_ * std::abs(vy) * 100.0;
  }

  // ─── 最优速度搜索 ──────────────────────────────

  geometry_msgs::msg::Twist find_best_velocity(const geometry_msgs::msg::Twist& desired)
  {
    double best_cost = 1e9;
    double best_vx = 0.0, best_vy = 0.0, best_vtheta = 0.0;

    double vx_s = (max_vel_x_ - min_vel_x_) / std::max(1, vx_samples_ - 1);
    double vy_s = (max_vel_y_ - min_vel_y_) / std::max(1, vy_samples_ - 1);
    double vt_s = (max_vel_theta_ - min_vel_theta_) / std::max(1, vtheta_samples_ - 1);

    for (int i = 0; i < vx_samples_; ++i) {
      double vx = min_vel_x_ + i * vx_s;
      for (int j = 0; j < vy_samples_; ++j) {
        double vy = min_vel_y_ + j * vy_s;
        for (int k = 0; k < vtheta_samples_; ++k) {
          double vt = min_vel_theta_ + k * vt_s;
          double cost = score_trajectory(vx, vy, vt,
                                         desired.linear.x, desired.angular.z);
          if (cost < best_cost) {
            best_cost = cost;
            best_vx = vx; best_vy = vy; best_vtheta = vt;
          }
        }
      }
    }

    if (best_cost >= 1e9) {
      for (int k = 0; k < vtheta_samples_ * 2; ++k) {
        double vt = min_vel_theta_ + k *
          (max_vel_theta_ - min_vel_theta_) / (vtheta_samples_ * 2 - 1);
        double cost = score_trajectory(0.0, 0.0, vt, 0.0, 0.0, M_PI);
        if (cost < best_cost) {
          best_cost = cost; best_vx = 0.0; best_vy = 0.0; best_vtheta = vt;
        }
      }
    }

    if (best_cost >= 1e9) {
      best_vx = 0.0; best_vy = 0.0;
      best_vtheta = search_rotation_dir_ * max_vel_theta_;
    }

    auto twist = geometry_msgs::msg::Twist();
    twist.linear.x = best_vx;
    twist.linear.y = best_vy;
    twist.angular.z = best_vtheta;
    return twist;
  }

  void publish_stop()
  {
    auto s = geometry_msgs::msg::Twist();
    cmd_vel_output_publisher_->publish(s);
  }

  // ─── 常量 ────────────────────────────────────────

  enum Cost : uint8_t { FREE = 0, UNKNOWN = 255, INSCRIBED = 253, OCCUPIED = 254 };

  // ─── 状态 ────────────────────────────────────────

  AvoidState avoid_state_ = NORMAL;
  double lateral_direction_ = 0.0;
  double lateral_distance_ = 0.0;
  double lateral_limit_ = 0.0;  // 当前横移操作的动态上限(米)，由障碍物位置实时计算

  // ─── 订阅/发布 ──────────────────────────────────

  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_input_subscription_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_output_publisher_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_pub_;
  rclcpp::TimerBase::SharedPtr control_timer_;

  std::string scan_topic_, cmd_vel_input_topic_, cmd_vel_output_topic_;

  // ─── 代价地图 ────────────────────────────────────

  std::vector<uint8_t> costmap_data_;
  double costmap_width_, costmap_height_, costmap_resolution_;
  double costmap_origin_x_, costmap_origin_y_;
  int costmap_cells_x_, costmap_cells_y_;
  double inflation_radius_, robot_radius_;

  // ─── 参数 ───────────────────────────────────────

  double safety_distance_, detection_range_, detection_angle_, stop_distance_;
  bool use_active_avoidance_;
  int vx_samples_, vy_samples_, vtheta_samples_;
  double min_vel_x_, max_vel_x_, min_vel_y_, max_vel_y_;
  double min_vel_theta_, max_vel_theta_;
  double sim_time_, sim_granularity_;
  double obstacle_weight_, heading_weight_, speed_weight_, lateral_weight_;
  int obstacle_cost_threshold_;
  double forward_check_angle_;
  double max_lateral_distance_, min_lateral_clearance_;
  double search_rotation_dir_ = 1.0;

  // ─── 数据 ───────────────────────────────────────

  sensor_msgs::msg::LaserScan::SharedPtr latest_scan_;
  geometry_msgs::msg::Twist::SharedPtr latest_cmd_vel_;
  std::mutex scan_mutex_, cmd_mutex_;
  rclcpp::Time last_scan_time_, last_cmd_vel_time_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ObstacleAvoidance>());
  rclcpp::shutdown();
  return 0;
}
