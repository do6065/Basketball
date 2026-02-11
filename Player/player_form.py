import cv2
import numpy as np
import os

# --- 1. 모델 및 설정 파일 경로 ---
# 스크립트가 있는 디렉토리의 절대 경로를 가져옵니다.
script_dir = os.path.dirname(os.path.abspath(__file__))

# 위에서 다운로드한 파일들의 경로를 정확하게 지정합니다.
protoFile = os.path.join(script_dir, "pose_deploy_linevec_faster_4_stages.prototxt")
weightsFile = os.path.join(script_dir, "pose_iter_160000.caffemodel")
# 분석할 이미지 파일
imageFile = os.path.join(script_dir, "player_shooting.jpg")

# --- 2. 신체 부위 및 연결 관계 정의 (MPII 데이터셋 기준) ---
# MPII 데이터셋에서 사용하는 신체 부위 15개
BODY_PARTS = { "Head": 0, "Neck": 1, "RShoulder": 2, "RElbow": 3, "RWrist": 4,
               "LShoulder": 5, "LElbow": 6, "LWrist": 7, "RHip": 8, "RKnee": 9,
               "RAnkle": 10, "LHip": 11, "LKnee": 12, "LAnkle": 13, "Chest": 14,
               "Background": 15 }

# 신체 부위를 연결하여 뼈대를 그리기 위한 순서쌍
POSE_PAIRS = [ ["Head", "Neck"], ["Neck", "RShoulder"], ["RShoulder", "RElbow"],
               ["RElbow", "RWrist"], ["Neck", "LShoulder"], ["LShoulder", "LElbow"],
               ["LElbow", "LWrist"], ["Neck", "Chest"], ["Chest", "RHip"], ["RHip", "RKnee"],
               ["RKnee", "RAnkle"], ["Chest", "LHip"], ["LHip", "LKnee"], ["LKnee", "LAnkle"] ]

# --- 3. 이미지 및 네트워크 불러오기 ---
# 분석할 이미지 읽기
image = cv2.imread(imageFile)
if image is None:
    print(f"오류: '{imageFile}' 파일을 열 수 없습니다.")
    exit()

# 이미지의 높이와 너비
imageHeight, imageWidth, _ = image.shape

# 네트워크(모델) 불러오기
net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)

# --- 4. 이미지 전처리 및 추론 실행 ---
# 네트워크에 입력할 이미지 준비 (blob 생성)
# 이미지를 모델이 가장 안정적으로 처리하는 정사각형 크기로 변환합니다.
inHeight = 368
inWidth = 368
inpBlob = cv2.dnn.blobFromImage(image, 1.0 / 255, (inWidth, inHeight), (0, 0, 0), swapRB=False, crop=False)

# 네트워크에 blob 입력
net.setInput(inpBlob)

# 네트워크 순방향 실행 (추론)
output = net.forward()

# --- 5. 추론 결과 파싱 및 시각화 ---
# output.shape[0]는 신체 부위 개수, shape[1]은 히트맵 높이, shape[2]는 히트맵 너비
H = output.shape[2]
W = output.shape[3]

# 검출된 신체 부위(keypoints)의 위치를 저장할 리스트
points = []
for i in range(len(BODY_PARTS) - 1): # Background 제외
    # 각 신체 부위에 대한 히트맵(heatmap)
    probMap = output[0, i, :, :]

    # 히트맵에서 가장 확률이 높은 지점 찾기
    minVal, prob, minLoc, point = cv2.minMaxLoc(probMap)

    # 원본 이미지 비율에 맞게 좌표 스케일링
    x = (imageWidth * point[0]) / W
    y = (imageHeight * point[1]) / H

    # 검출된 확률(confidence)이 특정 임계값보다 낮으면 해당 부위는 제외
    threshold = 0.1
    if prob > threshold:
        points.append((int(x), int(y)))
    else:
        points.append(None)

# --- 6. 결과 이미지에 뼈대 그리기 ---
# 원본 이미지를 복사하여 그리기 작업 수행
imageCopy = image.copy()

# 뼈대(skeleton) 및 관절(keypoint) 그리기
for pair in POSE_PAIRS:
    partA = BODY_PARTS[pair[0]]
    partB = BODY_PARTS[pair[1]]

    # 두 관절이 모두 검출된 경우에만 선과 원을 그림
    if points[partA] and points[partB]:
        cv2.line(imageCopy, points[partA], points[partB], (0, 255, 0), 2, lineType=cv2.LINE_AA)
        cv2.circle(imageCopy, points[partA], 3, (0, 0, 255), thickness=-1, lineType=cv2.FILLED)
        cv2.circle(imageCopy, points[partB], 3, (0, 0, 255), thickness=-1, lineType=cv2.FILLED)

# --- 7. 결과 출력 ---
# 결과 이미지 저장
cv2.imwrite(os.path.join(script_dir, "openpose_output.jpg"), imageCopy)

# (선택) 화면에 결과 이미지 표시
# cv2.imshow('OpenPose Keypoints', imageCopy)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

print("분석이 완료되었습니다. 'openpose_output.jpg' 파일로 결과가 저장되었습니다.")
