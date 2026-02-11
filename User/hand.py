import cv2
import numpy as np
import os

def calculate_angle(a, b, c):
    """세 점 a, b, c가 주어졌을 때, 점 b에서의 각도를 계산합니다."""
    a = np.array(a)  # 첫 번째 점
    b = np.array(b)  # 중간 점 (각도를 계산할 꼭짓점)
    c = np.array(c)  # 세 번째 점

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle
    return angle

def main():
    # 스크립트가 있는 디렉토리의 절대 경로를 가져옵니다.
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # --- 1. OpenPose 모델 및 설정 불러오기 ---
    protoFile = os.path.join(script_dir, "pose_deploy_linevec_faster_4_stages.prototxt")
    weightsFile = os.path.join(script_dir, "pose_iter_160000.caffemodel")
    
    # MPII 데이터셋 기준 신체 부위
    BODY_PARTS = { "Head": 0, "Neck": 1, "RShoulder": 2, "RElbow": 3, "RWrist": 4,
                   "LShoulder": 5, "LElbow": 6, "LWrist": 7, "RHip": 8, "RKnee": 9,
                   "RAnkle": 10, "LHip": 11, "LKnee": 12, "LAnkle": 13, "Chest": 14,
                   "Background": 15 }

    POSE_PAIRS = [ ["Head", "Neck"], ["Neck", "RShoulder"], ["RShoulder", "RElbow"],
                   ["RElbow", "RWrist"], ["Neck", "LShoulder"], ["LShoulder", "LElbow"],
                   ["LElbow", "LWrist"], ["Neck", "Chest"], ["Chest", "RHip"], ["RHip", "RKnee"],
                   ["RKnee", "RAnkle"], ["Chest", "LHip"], ["LHip", "LKnee"], ["LKnee", "LAnkle"] ]

    # 네트워크 불러오기
    try:
        net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)
    except cv2.error as e:
        print(f"오류: 모델 파일을 불러올 수 없습니다. '{protoFile}' 또는 '{weightsFile}' 파일이 있는지 확인하세요.")
        print(f"OpenCV 오류: {e}")
        return

    # 웹캠 열기
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("오류: 웹캠을 열 수 없습니다.")
        return
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("웹캠을 시작합니다. 'q' 키를 누르면 종료됩니다.")

    while cap.isOpened():
        # 웹캠에서 프레임 읽기
        success, frame = cap.read()
        if not success:
            print("웹캠 프레임을 받아오지 못했습니다.")
            break

        # 이미지를 좌우 반전 (거울 모드)
        frame = cv2.flip(frame, 1)

        # --- 2. OpenPose 추론 실행 ---
        inWidth = 368
        inHeight = 368
        inpBlob = cv2.dnn.blobFromImage(frame, 1.0 / 255, (inWidth, inHeight), (0, 0, 0), swapRB=False, crop=False)
        net.setInput(inpBlob)
        output = net.forward()

        # --- 3. 추론 결과 파싱 ---
        H = output.shape[2]
        W = output.shape[3]
        points = []
        for i in range(len(BODY_PARTS) - 1):
            probMap = output[0, i, :, :]
            minVal, prob, minLoc, point = cv2.minMaxLoc(probMap)
            x = (frame_width * point[0]) / W
            y = (frame_height * point[1]) / H

            threshold = 0.1
            if prob > threshold:
                points.append((int(x), int(y)))
            else:
                points.append(None)

        # --- 4. 뼈대 및 각도 계산/그리기 ---
        # 뼈대 그리기
        for pair in POSE_PAIRS:
            partA = BODY_PARTS[pair[0]]
            partB = BODY_PARTS[pair[1]]
            if points[partA] and points[partB]:
                cv2.line(frame, points[partA], points[partB], (0, 255, 0), 2)
                cv2.circle(frame, points[partA], 5, (0, 0, 255), thickness=-1, lineType=cv2.FILLED)
                cv2.circle(frame, points[partB], 5, (0, 0, 255), thickness=-1, lineType=cv2.FILLED)

        # 오른쪽 팔꿈치 각도 계산 (오른손잡이 슈터 기준)
        shoulder = points[BODY_PARTS["RShoulder"]]
        elbow = points[BODY_PARTS["RElbow"]]
        wrist = points[BODY_PARTS["RWrist"]]

        if shoulder and elbow and wrist:
            angle = calculate_angle(shoulder, elbow, wrist)

            # 피드백 제공
            feedback = ""
            if angle > 160:
                feedback = "Good Release!"
            elif angle < 90 and angle > 30:
                feedback = "Ready Position"
            
            # 팔꿈치 위치에 각도와 피드백 텍스트 표시
            cv2.putText(frame, f"{int(angle)} deg", 
                        (elbow[0] + 10, elbow[1]), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, feedback, (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

        # 결과 이미지를 화면에 보여줌
        cv2.imshow('Shot Form Analysis', frame)

        # 'q' 키를 누르면 루프 탈출
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 자원 해제
    cap.release()
    cv2.destroyAllWindows()
    print("프로그램을 종료합니다.")

if __name__ == "__main__":
    main()
