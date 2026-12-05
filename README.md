# workshop_5
## NAME: PRIYANKA P
## REG NO.: 212224230212
# License Plate Detection using OpenCV and Haar Cascade Classifier
## Aim
To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, draw bounding boxes, crop the detected region, and blur the license plate to improve privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

## Software Used
Python 3.7 or above  
OpenCV (opencv-python)  
NumPy  
Matplotlib  
Jupyter Notebook (Anaconda)  
Haar Cascade File: haarcascade_russian_plate_number.xml

## Algorithm
Import necessary libraries such as OpenCV and Matplotlib  
Read the input vehicle image  
Convert the original image to grayscale for faster computation  
Load the Haar Cascade classifier for license plate detection  
Detect license plate using detectMultiScale function  
Draw rectangle around detected area  
Crop the detected region using numpy slicing with (x, y, w, h) values  
Apply median blurring on the cropped region  
Replace the original region with blurred version  
Display final result using Matplotlib


## Program
```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('car_plate.jpeg')
def display(img):
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.show()
display(img)
plate_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'
)

def detect_plate(img):
    img_copy = img.copy()

    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)
    plate_rects = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in plate_rects:
        cv2.rectangle(img_copy, (x, y), (x + w, y + h), (0, 0, 255), 3)

    return img_copy

result = detect_plate(img)
display(result)
def detect_and_blur_plate(img):
    img_copy = img.copy()
    
    plate_rects = plate_cascade.detectMultiScale(img_copy, scaleFactor=1.1, minNeighbors=5)
    
    for (x, y, w, h) in plate_rects:
        roi = img_copy[y:y+h, x:x+w]
        roi = cv2.medianBlur(roi, 15)
        img_copy[y:y+h, x:x+w] = roi
    
    return img_copy
result = detect_and_blur_plate(img)
```

## Output
<br>
<img width="1237" height="717" alt="image" src="https://github.com/user-attachments/assets/149a5fb1-440f-414a-b17a-24e60d1ddf92" />
<br>

<img width="1237" height="726" alt="image" src="https://github.com/user-attachments/assets/bcd5b1e6-6101-4e01-89eb-55d7a60eafef" />

<br>

<img width="1261" height="727" alt="image" src="https://github.com/user-attachments/assets/c6de1429-735a-4500-8d4b-1721f4fb9d1f" />



## Modification Done

Parameter tuning was performed by adjusting scaleFactor and minNeighbors values in detectMultiScale to improve accuracy and reduce false detections. Median blur was applied to protect license plate information.

## Result

The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.

## Conclusion

This workshop demonstrates how classical computer vision methods like Haar Cascades can be used for real-time applications such as automated toll systems, smart parking, and traffic surveillance. Proper preprocessing and parameter tuning significantly improve detection results.


