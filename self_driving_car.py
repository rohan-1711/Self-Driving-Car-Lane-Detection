# ============================================
# Self-Driving Car - Lane Detection & Control
# Slash Mark Internship - Task 5
# Name: Rohan Gunjal
# ============================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

print("="*70)
print("SELF-DRIVING CAR SYSTEM - LANE DETECTION & CONTROL")
print("="*70)

# ---- STEP 1: Generate Synthetic Road Video ----
print("\n📹 Generating synthetic road video...")

def create_synthetic_road(width=640, height=480, num_frames=50):
    """Create synthetic road frames with lane markings"""
    frames = []
    
    for frame_num in range(num_frames):
        frame = np.ones((height, width, 3), dtype=np.uint8) * 100  # Gray road
        
        # Left lane line
        left_x_start = 150 + int(20 * np.sin(frame_num * 0.1))
        left_points = np.array([
            [left_x_start, height],
            [left_x_start - 50, 0]
        ], dtype=np.int32)
        cv2.polylines(frame, [left_points], False, (255, 255, 0), 3)
        
        # Right lane line
        right_x_start = 490 + int(20 * np.sin(frame_num * 0.1))
        right_points = np.array([
            [right_x_start, height],
            [right_x_start + 50, 0]
        ], dtype=np.int32)
        cv2.polylines(frame, [right_points], False, (255, 255, 0), 3)
        
        # Center line (dashed)
        center_x = (left_x_start + right_x_start) // 2
        for y in range(0, height, 20):
            cv2.line(frame, (center_x, y), (center_x, y+10), (255, 255, 255), 2)
        
        frames.append(frame)
    
    return frames

# Generate synthetic road
road_frames = create_synthetic_road()
print(f"✅ Generated {len(road_frames)} frames of synthetic road")

# ---- STEP 2: Lane Detection Pipeline ----
print("\n🎯 Building lane detection pipeline...")

class LaneDetector:
    def __init__(self, frame_width=640, frame_height=480):
        self.width = frame_width
        self.height = frame_height
        self.left_lane_history = deque(maxlen=10)
        self.right_lane_history = deque(maxlen=10)
    
    def region_of_interest(self, img):
        """Mask the region of interest (bottom half of image)"""
        mask = np.zeros_like(img)
        vertices = np.array([
            [0, self.height],
            [0, self.height // 2],
            [self.width, self.height // 2],
            [self.width, self.height]
        ], dtype=np.int32)
        cv2.fillPoly(mask, [vertices], 255)
        masked = cv2.bitwise_and(img, mask)
        return masked
    
    def detect_lanes(self, frame):
        """Detect lane lines using Canny edge detection and Hough transform"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Region of interest
        masked_edges = self.region_of_interest(edges)
        
        # Hough line transform
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=1,
            theta=np.pi/180,
            threshold=50,
            minLineLength=20,
            maxLineGap=20
        )
        
        left_lane = None
        right_lane = None
        
        if lines is not None:
            left_slopes = []
            right_slopes = []
            left_lines = []
            right_lines = []
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Avoid division by zero and very vertical lines
                if x2 - x1 == 0:
                    continue
                
                slope = (y2 - y1) / (x2 - x1)
                
                # Left lane (negative slope)
                if slope < -0.3 and x1 < self.width // 2:
                    left_slopes.append(slope)
                    left_lines.append(line[0])
                # Right lane (positive slope)
                elif slope > 0.3 and x1 > self.width // 2:
                    right_slopes.append(slope)
                    right_lines.append(line[0])
            
            # Average left lane
            if left_lines:
                left_lanes_avg = np.mean(left_lines, axis=0)
                left_lane = left_lanes_avg.astype(int)
                self.left_lane_history.append(left_lane)
            
            # Average right lane
            if right_lines:
                right_lanes_avg = np.mean(right_lines, axis=0)
                right_lane = right_lanes_avg.astype(int)
                self.right_lane_history.append(right_lane)
        
        return left_lane, right_lane
    
    def draw_lanes(self, frame, left_lane, right_lane):
        """Draw detected lanes on frame"""
        output = frame.copy()
        
        if left_lane is not None:
            x1, y1, x2, y2 = left_lane
            cv2.line(output, (x1, y1), (x2, y2), (0, 255, 0), 3)  # Green
        
        if right_lane is not None:
            x1, y1, x2, y2 = right_lane
            cv2.line(output, (x1, y1), (x2, y2), (0, 255, 0), 3)  # Green
        
        return output

# ---- STEP 3: PID Controller ----
print("⚙️ Initializing PID steering controller...")

class PIDController:
    def __init__(self, kp=0.01, ki=0.001, kd=0.1):
        self.kp = kp  # Proportional gain
        self.ki = ki  # Integral gain
        self.kd = kd  # Derivative gain
        self.integral = 0
        self.previous_error = 0
    
    def calculate_steering(self, error):
        """Calculate steering angle based on lane deviation error"""
        # Proportional term
        p_term = self.kp * error
        
        # Integral term (accumulate error)
        self.integral += error
        i_term = self.ki * self.integral
        
        # Derivative term (rate of change)
        d_term = self.kd * (error - self.previous_error)
        
        # Total steering output
        steering = p_term + i_term + d_term
        
        # Clamp steering to [-1, 1]
        steering = np.clip(steering, -1, 1)
        
        self.previous_error = error
        
        return steering

# ---- STEP 4: Calculate Lane Center & Error ----
print("📊 Setting up lane analysis...")

def calculate_lane_center(left_lane, right_lane, frame_width):
    """Calculate the center of the lane"""
    if left_lane is not None and right_lane is not None:
        left_x = left_lane[0]  # Left lane x-coordinate
        right_x = right_lane[0]  # Right lane x-coordinate
        center = (left_x + right_x) // 2
    elif left_lane is not None:
        center = left_lane[0] + 50  # Estimate 100 pixels from left lane
    elif right_lane is not None:
        center = right_lane[0] - 50  # Estimate 100 pixels from right lane
    else:
        center = frame_width // 2  # Default to center
    
    return center

# ---- STEP 5: Process Frames & Detect Lanes ----
print("\n🚗 Processing road frames...")

detector = LaneDetector()
controller = PIDController(kp=0.5, ki=0.05, kd=0.2)

steering_history = []
lane_centers = []
errors = []

for frame_idx, frame in enumerate(road_frames):
    # Detect lanes
    left_lane, right_lane = detector.detect_lanes(frame)
    
    # Draw detected lanes
    frame_with_lanes = detector.draw_lanes(frame, left_lane, right_lane)
    
    # Calculate lane center and error
    lane_center = calculate_lane_center(left_lane, right_lane, detector.width)
    frame_center = detector.width // 2
    error = frame_center - lane_center
    
    # Calculate steering correction
    steering = controller.calculate_steering(error)
    
    # Record metrics
    steering_history.append(steering)
    lane_centers.append(lane_center)
    errors.append(error)
    
    # Add HUD to frame
    cv2.putText(frame_with_lanes, f"Lane Center: {lane_center}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame_with_lanes, f"Error: {error:.0f}px", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame_with_lanes, f"Steering: {steering:.3f}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if abs(steering) < 0.5 else (0, 0, 255), 2)
    
    # Draw center line
    cv2.line(frame_with_lanes, (frame_center, detector.height), (frame_center, 0), (255, 0, 0), 2)
    cv2.circle(frame_with_lanes, (lane_center, detector.height), 5, (0, 0, 255), -1)

print(f"✅ Processed {len(road_frames)} frames")

# ---- STEP 6: Visualization ----
print("\n📈 Generating performance plots...")

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# Plot 1: Lane Center Over Time
axes[0, 0].plot(lane_centers, label='Detected Lane Center', linewidth=2)
axes[0, 0].axhline(y=320, color='r', linestyle='--', label='Desired Center')
axes[0, 0].set_xlabel('Frame')
axes[0, 0].set_ylabel('X-Position (pixels)')
axes[0, 0].set_title('Lane Center Tracking')
axes[0, 0].legend()
axes[0, 0].grid()

# Plot 2: Lane Detection Error
axes[0, 1].plot(errors, color='orange', linewidth=2)
axes[0, 1].axhline(y=0, color='r', linestyle='--')
axes[0, 1].set_xlabel('Frame')
axes[0, 1].set_ylabel('Error (pixels)')
axes[0, 1].set_title('Lane Detection Error Over Time')
axes[0, 1].grid()

# Plot 3: Steering Output
axes[1, 0].plot(steering_history, color='green', linewidth=2)
axes[1, 0].axhline(y=0, color='r', linestyle='--')
axes[1, 0].set_xlabel('Frame')
axes[1, 0].set_ylabel('Steering Angle')
axes[1, 0].set_title('PID Controller Steering Output')
axes[1, 0].set_ylim(-1, 1)
axes[1, 0].grid()

# Plot 4: Summary Statistics
summary_text = f"""
SYSTEM PERFORMANCE SUMMARY

Total Frames Processed: {len(road_frames)}
Average Lane Center: {np.mean(lane_centers):.1f} px
Average Error: {np.mean(errors):.1f} px
Max Error: {np.max(np.abs(errors)):.1f} px
Average Steering: {np.mean(steering_history):.3f}

Lane Detection Success Rate: {sum(1 for e in errors if abs(e) < 50) / len(errors) * 100:.1f}%
Max Steering Adjustment: {np.max(np.abs(steering_history)):.3f}
"""

axes[1, 1].text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
axes[1, 1].axis('off')

plt.tight_layout()
plt.savefig('self_driving_car_analysis.png', dpi=100, bbox_inches='tight')
print("✅ Analysis plots saved as 'self_driving_car_analysis.png'")
plt.show()

# ---- STEP 7: Save Results ----
print("\n" + "="*70)
print("LANE DETECTION & CONTROL RESULTS")
print("="*70)
print(f"✅ Frames Processed: {len(road_frames)}")
print(f"✅ Average Lane Center: {np.mean(lane_centers):.1f} pixels")
print(f"✅ Average Error: {np.mean(errors):.1f} pixels")
print(f"✅ Max Error: {np.max(np.abs(errors)):.1f} pixels")
print(f"✅ Lane Detection Success Rate: {sum(1 for e in errors if abs(e) < 50) / len(errors) * 100:.1f}%")
print(f"✅ Average Steering Command: {np.mean(steering_history):.4f}")

# Save results to CSV
results_df = pd.DataFrame({
    'Frame': range(len(road_frames)),
    'Lane_Center': lane_centers,
    'Error': errors,
    'Steering': steering_history
})

import pandas as pd
results_df.to_csv('self_driving_results.csv', index=False)
print(f"✅ Results saved to 'self_driving_results.csv'")

print("\n" + "="*70)
print("✅ TASK 5 COMPLETE!")
print("="*70)