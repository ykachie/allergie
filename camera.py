import os
import cv2

def live_cam():
    # Try 1 first, if it fails, try 2
    cap = cv2.VideoCapture(1) 
    
    if not cap.isOpened():
        print("Iriun not found at Index 1, trying Index 0...")
        cap = cv2.VideoCapture(0)

    print("Iriun Feed Active! Press 'Space' to Scan Food, 'x' to Exit.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        cv2.imshow('Allergen Scanner (Iriun)', frame)

        key = cv2.waitKey(1) & 0xFF
        
        # Press Space to capture
        if key == ord(' '): 
            # Save the current frame as a file
            cv2.imwrite('captured_food.jpg', frame)
            print("Photo captured! Sending to model...")
            break 
        
        # Press x to close without scanning
        if key == ord('x'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return "captured_food.jpg" if os.path.exists('captured_food.jpg') else None
    
if __name__ == "__main__":    
    live_cam()
    
