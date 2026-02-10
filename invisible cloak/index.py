import cv2
import numpy as np
import time

# Open webcam
cap = cv2.VideoCapture(0)
time.sleep(3)  # Let camera warm up

# Capture the background frame
for i in range(60):
    ret, background = cap.read()
background = np.flip(background, axis=1)

print("Background captured successfully...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip the frame
    frame = np.flip(frame, axis=1)
    
    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define range for cloak color (RED in this case)
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    
    # Combine the masks
    mask = mask1 + mask2
    
    # Refine the mask (remove noise)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8))
    
    # Invert the mask
    mask_inv = cv2.bitwise_not(mask)
    
    # Segment out the red color part from the frame
    res1 = cv2.bitwise_and(frame, frame, mask=mask_inv)
    
    # Segment the background where cloak is present
    res2 = cv2.bitwise_and(background, background, mask=mask)
    
    # Combine both results
    final_output = cv2.addWeighted(res1, 1, res2, 1, 0)
    
    cv2.imshow("Invisibility Cloak", final_output)
    
    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

