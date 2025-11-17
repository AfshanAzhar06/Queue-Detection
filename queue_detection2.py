import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import math

class QueueDetectionSystem:
    def __init__(self):
        self.model = None
        self.queues = []
        self.queue_threshold = 120
        self.min_queue_length = 3
        self.queue_history = deque(maxlen=15)  # Increased history
        self.stable_queue_info = None  # Store stable queue information
        self.frames_stable = 0  # Counter for stability
        self.load_model()
    
    def load_model(self):
        """Load YOLO model for person detection"""
        try:
            print("Loading YOLOv8 model...")
            self.model = YOLO('yolov8n.pt')
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Model loading failed: {e}")
    
    def detect_people(self, frame):
        """Detect all people in frame with tracking"""
        # Enable tracking in YOLO
        results = self.model.track(frame, conf=0.4, classes=[0], persist=True, verbose=False)
        
        people = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                confidence = float(box.conf[0].cpu().numpy())
                
                # Get tracking ID if available
                track_id = int(box.id[0].cpu().numpy()) if box.id is not None else -1
                
                # Calculate center point and bottom point
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                bottom_x = center_x
                bottom_y = y2
                
                people.append({
                    'bbox': (x1, y1, x2, y2),
                    'center': (center_x, center_y),
                    'bottom': (bottom_x, bottom_y),
                    'confidence': confidence,
                    'track_id': track_id  # Add tracking ID
                })
        
        return people
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def detect_queue_orientation(self, people_positions):
        """Detect if queue is horizontal or vertical"""
        if len(people_positions) < 2:
            return 'unknown'
        
        # Calculate variance in x and y directions
        x_coords = [p[0] for p in people_positions]
        y_coords = [p[1] for p in people_positions]
        
        x_variance = np.var(x_coords)
        y_variance = np.var(y_coords)
        
        # If x variance is much larger, queue is horizontal
        if x_variance > y_variance * 1.5:
            return 'horizontal'
        # If y variance is much larger, queue is vertical
        elif y_variance > x_variance * 1.5:
            return 'vertical'
        else:
            return 'diagonal'
    
    def stabilize_queues(self, current_queues):
        """Advanced stabilization using moving average"""
        # Convert queues to a comparable format (number of people per queue)
        current_config = tuple(sorted([len(q) for q in current_queues]))
        
        # Add to history
        self.queue_history.append(current_config)
        
        # Need minimum frames to stabilize
        if len(self.queue_history) < 10:
            self.frames_stable = 0
            return current_queues
        
        # Count occurrences of each configuration
        config_counts = defaultdict(int)
        for config in self.queue_history:
            config_counts[config] += 1
        
        # Find most common configuration (appears in at least 70% of recent frames)
        most_common_config = max(config_counts.items(), key=lambda x: x[1])
        
        # Check if current matches most common
        if current_config == most_common_config[0]:
            self.frames_stable += 1
        else:
            self.frames_stable = 0
        
        # If stable for multiple frames, update stable info
        if self.frames_stable >= 5 or most_common_config[1] >= 10:
            self.stable_queue_info = {
                'num_queues': len(current_queues),
                'queue_sizes': [len(q) for q in current_queues],
                'total_people': sum(len(q) for q in current_queues)
            }
        
        return current_queues
    
    def filter_transient_detections(self, people):
        """Filter out people that appear briefly (likely detection errors)"""
        # This is a simple filter - in production, you'd use proper tracking
        # For now, we rely on confidence threshold
        filtered_people = [p for p in people if p['confidence'] > 0.45]
        return filtered_people
    def cluster_people_into_queues(self, people):
        """Cluster people into different queues based on proximity and alignment"""
        # Filter transient detections first
        people = self.filter_transient_detections(people)
        
        if len(people) < self.min_queue_length:
            return []
        
        queues = []
        assigned = set()
        
        # Sort people by position (left to right, top to bottom)
        sorted_people = sorted(people, key=lambda p: (p['bottom'][1], p['bottom'][0]))
        
        for i, person in enumerate(sorted_people):
            if i in assigned:
                continue
            
            current_queue = [person]
            current_queue_indices = [i]
            
            # Find nearby people who might be in same queue
            for j, other_person in enumerate(sorted_people):
                if j <= i or j in assigned:
                    continue
                
                # Check distance to last person in queue
                last_person = current_queue[-1]
                distance = self.calculate_distance(
                    last_person['bottom'], 
                    other_person['bottom']
                )
                
                # If close enough, might be in same queue
                if distance < self.queue_threshold:
                    # Check alignment with queue direction
                    if len(current_queue) >= 2:
                        # Calculate queue direction
                        positions = [p['bottom'] for p in current_queue]
                        orientation = self.detect_queue_orientation(positions)
                        
                        # Check if new person aligns with queue orientation
                        if self.is_aligned_with_queue(current_queue, other_person, orientation):
                            current_queue.append(other_person)
                            current_queue_indices.append(j)
                    else:
                        current_queue.append(other_person)
                        current_queue_indices.append(j)
            
            # If we found enough people, it's a valid queue
            if len(current_queue) >= self.min_queue_length:
                queues.append(current_queue)
                assigned.update(current_queue_indices)
        
        # Stabilize queue detection
        stable_queues = self.stabilize_queues(queues)
        
        return stable_queues
    
    def is_aligned_with_queue(self, queue, new_person, orientation):
        """Check if new person aligns with queue orientation"""
        if len(queue) < 2:
            return True
        
        last_person = queue[-1]
        second_last = queue[-2]
        
        # Get positions
        p1 = second_last['bottom']
        p2 = last_person['bottom']
        p3 = new_person['bottom']
        
        if orientation == 'horizontal':
            # Check if y-coordinate is similar
            y_diff = abs(p3[1] - p2[1])
            return y_diff < 50  # pixels tolerance
        
        elif orientation == 'vertical':
            # Check if x-coordinate is similar
            x_diff = abs(p3[0] - p2[0])
            return x_diff < 50  # pixels tolerance
        
        else:  # diagonal
            # Check angle consistency
            angle1 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
            angle2 = math.atan2(p3[1] - p2[1], p3[0] - p2[0])
            angle_diff = abs(angle1 - angle2)
            return angle_diff < 0.5  # radians tolerance
    
    def draw_queues(self, frame, queues):
        """Draw detected queues with stable labels"""
        colors = [
            (255, 0, 0),    # Blue
            (0, 255, 0),    # Green
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 128, 0),  # Orange
        ]
        
        for queue_idx, queue in enumerate(queues):
            color = colors[queue_idx % len(colors)]
            
            # Draw bounding boxes for each person
            for person_idx, person in enumerate(queue):
                x1, y1, x2, y2 = person['bbox']
                
                # Draw person box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Show tracking ID if available
                track_id = person.get('track_id', -1)
                if track_id != -1:
                    person_label = f"Q{queue_idx+1}-ID{track_id}"
                else:
                    person_label = f"Q{queue_idx+1}-P{person_idx+1}"
                
                cv2.putText(frame, person_label, (x1, y1-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw connecting lines
            if len(queue) > 1:
                points = [person['bottom'] for person in queue]
                for i in range(len(points) - 1):
                    cv2.line(frame, points[i], points[i+1], color, 3)
            
            # Queue label with stable count
            queue_positions = [p['bottom'] for p in queue]
            orientation = self.detect_queue_orientation(queue_positions)
            
            # Use stable info if available
            if self.stable_queue_info and queue_idx < len(self.stable_queue_info.get('queue_sizes', [])):
                stable_count = self.stable_queue_info['queue_sizes'][queue_idx]
                queue_label = f"Queue {queue_idx+1}: {stable_count} people ({orientation})"
            else:
                queue_label = f"Queue {queue_idx+1}: {len(queue)} people ({orientation})"
            
            # Draw label
            first_person = queue[0]
            x1, y1, x2, y2 = first_person['bbox']
            
            label_size = cv2.getTextSize(queue_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(frame, (x1, y1-40), (x1 + label_size[0] + 10, y1-10), color, -1)
            cv2.putText(frame, queue_label, (x1+5, y1-20), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def add_summary_overlay(self, frame, queues, total_people):
        """Add summary with stable information"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (500, 180), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # Stability indicator
        if self.frames_stable >= 5:
            stability = "LOCKED ✓"
            stability_color = (0, 255, 0)
        elif len(self.queue_history) >= 8:
            stability = "STABILIZING..."
            stability_color = (0, 165, 255)
        else:
            stability = "DETECTING..."
            stability_color = (0, 100, 255)
        
        cv2.putText(frame, f"Status: {stability}", (20, 40), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, stability_color, 2)
        
        # Use stable info if available
        if self.stable_queue_info and self.frames_stable >= 3:
            num_queues = self.stable_queue_info['num_queues']
            total = self.stable_queue_info['total_people']
            
            cv2.putText(frame, f"Total Queues: {num_queues} (Stable)", (20, 75), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Total People: {total} (Stable)", (20, 110), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # Show stable queue breakdown
            queue_text = "Queues: " + ", ".join([f"Q{i+1}({size})" 
                                                  for i, size in enumerate(self.stable_queue_info['queue_sizes'])])
            cv2.putText(frame, queue_text, (20, 145), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            # Show current detection
            cv2.putText(frame, f"Total Queues: {len(queues)}", (20, 75), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
            cv2.putText(frame, f"Total People: {total_people}", (20, 110), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
            
            if queues:
                queue_text = "Queues: " + ", ".join([f"Q{i+1}({len(q)})" for i, q in enumerate(queues)])
                cv2.putText(frame, queue_text, (20, 145), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
        
        return frame
    
    def process_frame(self, frame):
        """Process single frame for queue detection"""
        # Detect all people
        people = self.detect_people(frame)
        
        # Cluster people into queues
        queues = self.cluster_people_into_queues(people)
        
        # Draw queues on frame
        frame = self.draw_queues(frame, queues)
        
        # Add summary overlay
        frame = self.add_summary_overlay(frame, queues, len(people))
        
        return frame, queues
    
    def start_detection(self, source=0):
        """Start queue detection from camera or video"""
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Cannot open video source: {source}")
            return
        
        print("QUEUE DETECTION SYSTEM STARTED")
        print("Press 'q' to quit, 's' to screenshot, '+'/'-' to adjust threshold")
        print("-" * 50)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame, queues = self.process_frame(frame)
            
            # Display frame
            cv2.imshow('Queue Detection System', processed_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = cv2.getTickCount()
                cv2.imwrite(f'queue_detection_{timestamp}.jpg', processed_frame)
                print("Screenshot saved!")
            elif key == ord('+'):
                self.queue_threshold += 10
                print(f"Queue threshold increased to: {self.queue_threshold}")
            elif key == ord('-'):
                self.queue_threshold = max(50, self.queue_threshold - 10)
                print(f"Queue threshold decreased to: {self.queue_threshold}")
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    print("MALL QUEUE DETECTION SYSTEM")
    print("=" * 40)
    
    # Initialize queue detection
    detector = QueueDetectionSystem()
    
    if not detector.model:
        print("Failed to load detection model")
        return
    
    # Start detection (use 0 for webcam, or provide video file path)
    detector.start_detection(source="queue4.mp4")

if __name__ == "__main__":
    main()