# AirDraw 프로젝트 상세 문서

## 목차
1. [프로젝트 개요](#프로젝트-개요)
2. [아키텍처](#아키텍처)
3. [핵심 컴포넌트](#핵심-컴포넌트)
4. [제스처 인식 시스템](#제스처-인식-시스템)
5. [캔버스 시스템](#캔버스-시스템)
6. [데이터 흐름](#데이터-흐름)
7. [설치 및 실행](#설치-및-실행)
8. [개발 가이드](#개발-가이드)

---

## 프로젝트 개요

**AirDraw**는 MediaPipe와 OpenCV를 활용하여 손동작만으로 공중에 그림을 그릴 수 있는 컴퓨터 비전 애플리케이션입니다.

### 주요 기능
- **실시간 손 추적**: MediaPipe를 통한 21개 랜드마크 감지
- **4가지 제스처 모드**: 그리기, 호버, 지우기, 이동
- **3가지 도형 지원**: 선(Line), 원(Circle), 사각형(Square)
- **3가지 색상**: 파란색, 초록색, 빨간색
- **스무딩 버퍼**: 손떨림 방지를 위한 5프레임 평균화
- **배경 전환**: 카메라 배경 ↔ 검은 배경

### 기술 스택
- **Python 3.9+**
- **MediaPipe 0.10.14**: 손 랜드마크 감지
- **OpenCV 4.10+**: 이미지 처리 및 UI 렌더링
- **NumPy 2.0+**: 수학 연산

---

## 아키텍처

```
┌─────────────────────────────────────────────────────────┐
│                     airdraw.py (Main)                    │
│                  - 웹캠 캡처 루프                          │
│                  - 키보드 입력 처리                        │
└────────────────┬────────────────────────┬────────────────┘
                 │                        │
                 ▼                        ▼
        ┌────────────────┐      ┌────────────────┐
        │  HandDetector  │      │     Canvas     │
        │   (hands.py)   │      │  (canvas.py)   │
        └────────┬───────┘      └────────┬───────┘
                 │                       │
                 │                       │
        ┌────────▼───────┐      ┌───────▼────────┐
        │   MediaPipe    │      │  Shape Objects │
        │   - Hands API  │      │  - Line        │
        │   - Landmarks  │      │  - Circle      │
        └────────────────┘      │  - Square      │
                                └────────────────┘
                 │
                 ▼
        ┌────────────────┐
        │   util.py      │
        │  - 벡터 연산    │
        │  - 거리 계산    │
        └────────────────┘
```

---

## 핵심 컴포넌트

### 1. airdraw.py (메인 실행 파일)

#### 역할
- 웹캠 초기화 및 프레임 캡처
- HandDetector와 Canvas 인스턴스 관리
- 키보드 입력 처리

#### 주요 함수

**`main()`** - 메인 루프
```python
def main():
    cap = cv.VideoCapture(0)  # 웹캠 열기
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

    canvas = Canvas(height, width)
    detector = HandDetector()

    while True:
        ret, frame = cap.read()
        frame = cv.flip(frame, 1)  # 좌우 반전 (거울 모드)

        # 1. 손 제스처 감지
        gesture_metadata = detector.get_gesture_metadata(frame)

        # 2. 캔버스 업데이트 및 렌더링
        frame = canvas.update_and_draw(frame, gesture_metadata)

        # 3. 손 랜드마크 그리기
        detector.draw_landmarks(frame)

        cv.imshow("Airdraw", frame)

        # 키보드 입력 처리
        stroke = cv.waitKey(1) & 0xff
        if stroke == ord('b'):  # 배경 전환
            canvas.switch_background()
        if stroke == ord('q') or stroke == 27:  # 종료
            break
```

**`replay(fname)`** - 비디오 파일 재생 및 테스트
- 녹화된 비디오에 AirDraw 적용
- 디버깅 및 데모용

---

### 2. hands.py (손 감지 및 제스처 인식)

#### 핵심 클래스

##### **`Gesture(Enum)`** - 제스처 타입 정의
```python
class Gesture(Enum):
    DRAW = 'DRAW'           # 그리기
    HOVER = 'HOVER'         # 호버 (아무것도 안함)
    ERASE = 'ERASE'         # 지우기
    TRANSLATE = 'TRANSLATE' # 이동
```

##### **`LandmarkBuffer`** - 랜드마크 스무딩 버퍼

**목적**: 손떨림으로 인한 노이즈 제거

**구조**:
```python
class LandmarkBuffer():
    def __init__(self, max_size):
        self.buf = deque([], maxlen=max_size)  # 링버퍼 (최대 5개)

    def push_landmark(self, element):
        """새 랜드마크 추가"""
        self.buf.append(element)

    def average_landmarks(self):
        """버퍼 내 모든 랜드마크의 평균 계산"""
        # 21개 포인트 각각의 x, y, z 좌표 평균
        res = [[0]*3 for i in range(21)]
        for landmark in self.buf:
            for i, vec in enumerate(landmark):
                res[i][0] += vec[0]
                res[i][1] += vec[1]
                res[i][2] += vec[2]
        # 평균화
        for i, vec in enumerate(res):
            res[i][0] /= len(self.buf)
            res[i][1] /= len(self.buf)
            res[i][2] /= len(self.buf)
        return res

    def displacement(self):
        """마지막 두 랜드마크 간의 변위 계산 (이동 모드용)"""
        if len(self.buf) < 2:
            return [[0]*3 for i in range(21)]
        # buf[-1] - buf[-2]
        res = [[0]*3 for i in range(21)]
        for i in range(21):
            for j in range(3):
                res[i][j] = self.buf[-1][i][j] - self.buf[-2][i][j]
        return res
```

##### **`HandDetector`** - 손 감지 및 제스처 분석

**초기화** (`hands.py:61-71`):
```python
def __init__(self, mode=False, max_hands=1):
    self.max_hands = max_hands
    self.mode = mode
    self.hands = mp.solutions.hands.Hands(self.mode, self.max_hands)
    self.drawing = mp.solutions.drawing_utils
    self.hand_connections = mp.solutions.hands.HAND_CONNECTIONS
    self.translation_buffer = LandmarkBuffer(5)
```

**주요 메서드**:

1. **`detect_landmarks(frame)`** (`hands.py:73-93`)
   - MediaPipe로 손 랜드마크 감지
   - 21개 포인트의 (idx, x, y) 반환

   ```python
   def detect_landmarks(self, frame):
       img_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
       self.results = self.hands.process(img_rgb)

       landmarks = []
       if self.results.multi_hand_landmarks:
           my_hand = self.results.multi_hand_landmarks[0]
           for idx, landmark in enumerate(my_hand.landmark):
               height, width, _ = frame.shape
               x, y = int(landmark.x * width), int(landmark.y * height)
               landmarks.append((idx, x, y))
       return landmarks
   ```

2. **`detect_gesture(landmarks, threshold=0.70)`** (`hands.py:104-165`)
   - 손가락 각도 분석으로 제스처 인식
   - 벡터 내적을 이용한 코사인 각도 계산

   **제스처 감지 로직**:

   | 제스처 | 손가락 상태 | 조건 |
   |--------|-------------|------|
   | HOVER | 검지만 펴짐 | `cos(palm_index, index) > 0.7` <br> 나머지 손가락 구부림 |
   | DRAW | 검지+중지 펴짐 | `cos(palm_index, index) > 0.7` <br> `cos(palm_mid, middle) > 0.7` <br> 약지+새끼 구부림 |
   | ERASE | 검지+중지+약지 펴짐 | 3개 손가락 펴짐 <br> 새끼만 구부림 |
   | TRANSLATE | 검지+새끼 펴짐 | `cos(palm_index, index) > 0.7` <br> `cos(palm_pinky, pinky) > 0.7` <br> 중지+약지 구부림 |

   ```python
   # DRAW 예시
   if cos_angle(palm_index_vector, index_vector) > threshold and \
      cos_angle(palm_mid_vector, middle_vector) > threshold and \
      cos_angle(index_vector, ring_vector) < 0 and \
      cos_angle(index_vector, pinky_vector) < 0:
   
       return Gesture.DRAW
   ```

3. **`get_gesture_metadata(frame)`** (`hands.py:167-255`)
   - 전체 파이프라인 실행
   - 반환 딕셔너리:

   ```python
   {
       'gesture': Gesture,          # 인식된 제스처
       'idx_fing_tip': (r, c),      # 검지 끝 좌표
       'mid_fing_tip': (r, c),      # 중지 끝 좌표
       'ring_fing_tip': (r, c),     # 약지 끝 좌표
       'pinky_fing_tip': (r, c),    # 새끼 끝 좌표
       'origin': (r, c),            # 도형 중심 (DRAW/ERASE/TRANSLATE)
       'radius': float,             # 도형 반경
       'shift': (dr, dc)            # 이동 벡터 (TRANSLATE만)
   }
   ```

---

### 3. canvas.py (캔버스 및 그리기 시스템)

#### 핵심 클래스

##### **`Color(Enum)`** - BGR 색상 정의
```python
class Color(Enum):
    GRAY = (122, 122, 122)
    WHITE = (255, 255, 255)
    BLUE = (255, 0, 0)      # BGR 순서!
    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    PURPLE = (255, 0, 255)  # 그리기 미리보기
    YELLOW = (0, 255, 255)  # 지우기 미리보기
```

##### **`Shape(Enum)`** - 도형 타입
```python
class Shape(Enum):
    CIRCLE = Color.BLUE
    SQUARE = Color.GRAY
    LINE = Color.GREEN
```

##### **`Canvas`** - 메인 캔버스 클래스

**상태 관리** (`canvas.py:41-58`):
```python
def __init__(self, rows, columns):
    self.rows = rows
    self.columns = columns
    self.color = Color.BLUE
    self.shape = Shape.LINE

    # 저장된 도형들
    self.lines = {}        # {origin: Line 객체}
    self.circles = []      # [Circle 객체들]
    self.squares = []      # [Square 객체들]

    # 현재 그리는 중인 도형
    self.currLine = Line(None, self.color)
    self.currLine.active = False
    self.currCircle = Circle((-1, -1), -1, self.color)
    self.currCircle.active = False
    self.currSquare = Square((-1, -1), (-1, -1), self.color)
    self.currSquare.active = False

    self.blackout_background = False
```

**UI 버튼 시스템** (`canvas.py:63-138`):

`get_buttons_coords(frame_shape)` - 동적 버튼 레이아웃 생성

레이아웃 구조:
```
┌──────────────┬───────┬───────┬───────┐
│  Clear All   │ BLUE  │ GREEN │  RED  │
├──────────────┼───────────────────────┤
│              │                       │
│    LINE      │                       │
│              │                       │
├──────────────┤     Canvas Area      │
│              │                       │
│   CIRCLE     │                       │
│              │                       │
├──────────────┤                       │
│              │                       │
│   SQUARE     │                       │
│              │                       │
└──────────────┴───────────────────────┘
```

반환 형식:
```python
[
    ("Clear all", (122, 122, 122), (x1, y1), (x2, y2)),
    ("BLUE", (255, 0, 0), (x1, y1), (x2, y2)),
    ("GREEN", (0, 255, 0), (x1, y1), (x2, y2)),
    ("RED", (0, 0, 255), (x1, y1), (x2, y2)),
    ("LINE", (0, 255, 0), (x1, y1), (x2, y2)),
    ("CIRCLE", (255, 0, 0), (x1, y1), (x2, y2)),
    ("SQUARE", (122, 122, 122), (x1, y1), (x2, y2))
]
```

**버튼 충돌 감지** (`canvas.py:140-145`):
```python
def buttons_overlap(self, buttons_coords, fingertip_point):
    leftCoord, topCoord = buttons_coords[0]
    rightCoord, bottomCoord = buttons_coords[1]
    r, c = fingertip_point
    return leftCoord <= c <= rightCoord and topCoord <= r <= bottomCoord
```

**상태 업데이트** (`canvas.py:147-218`):

```python
def update_state(self, frame_shape, data={}):
    buttons_coord = self.get_buttons_coords(frame_shape)
    gesture = data.get("gesture", Gesture.HOVER)
    gesture_finger_points = [v for k, v in data.items() if k.endswith("_tip")]

    # 1. Clear 버튼 체크
    for coord in gesture_finger_points:
        if self.buttons_overlap(clear_button[2:], coord):
            self.end_drawing()
            self.lines = {}
            self.circles = []
            self.squares = []

    # 2. 색상 버튼 체크
    for color_button in color_buttons:
        for coord in gesture_finger_points:
            if self.buttons_overlap(color_button[2:], coord):
                self.color = new_color
                if gesture == Gesture.DRAW:
                    self.end_drawing()

    # 3. 도형 버튼 체크
    for shape_button in shape_buttons:
        for coord in gesture_finger_points:
            if self.buttons_overlap(shape_button[2:], coord):
                self.shape = new_shape
                if new_shape != self.shape and Gesture.DRAW:
                    self.end_drawing()

    # 4. 제스처별 처리
    if gesture == Gesture.DRAW:
        midpoint_r, midpoint_c = data.get('origin')
        if self.shape == Shape.LINE:
            self.push_point((midpoint_r, midpoint_c))
        elif self.shape == Shape.CIRCLE:
            self.update_circle((midpoint_r, midpoint_c))
        elif self.shape == Shape.SQUARE:
            self.update_square((midpoint_r, midpoint_c))

    elif gesture == Gesture.HOVER:
        self.end_drawing()

    elif gesture == Gesture.ERASE:
        self.erase_mode(midpoint, radius)

    elif gesture == Gesture.TRANSLATE:
        self.translate_mode(midpoint, radius, shift)
```

**렌더링** (`canvas.py:220-291`):

```python
def draw_canvas(self, frame, data):
    # 배경 처리
    if self.blackout_background:
        frame = np.zeros_like(frame)

    # 1. 버튼 그리기
    for button_metadata in buttons_coord:
        cv.rectangle(frame, top_left, bottom_right, color, -1)
        cv.putText(frame, button_str, position, ...)

        # 선택된 버튼 하이라이트
        if button_str == self.color.name or button_str == self.shape.name:
            cv.rectangle(frame, ..., Color.WHITE.value, 2)

    # 2. 제스처 미리보기
    if gesture == Gesture.DRAW:
        # 보라색 반투명 원
        cv.circle(img, center, radius, Color.PURPLE.value, -1)
        frame = cv.addWeighted(frame, 0.4, img, 0.6, 0)

    elif gesture == Gesture.ERASE:
        # 노란색 반투명 원
        cv.circle(img, center, radius, Color.YELLOW.value, -1)
        frame = cv.addWeighted(frame, 0.4, img, 0.6, 0)

    elif gesture == Gesture.TRANSLATE:
        # 흰색 반투명 원
        cv.circle(img, center, radius, Color.WHITE.value, -1)
        frame = cv.addWeighted(frame, 0.4, img, 0.6, 0)

    # 3. 저장된 도형들 그리기
    frame = self.draw_lines(frame)
    frame = self.draw_circles(frame)
    frame = self.draw_squares(frame)

    return frame
```

**도형 그리기 메서드**:

1. **`push_point(point)`** (`canvas.py:326-346`) - 선 그리기
   ```python
   def push_point(self, point):
       if self.currLine.active == False:
           line = Line(self.color, point)
           self.currLine = line
           self.lines[point] = self.currLine
       else:
           self.currLine.points.append(point)
   ```

2. **`update_circle(new_point)`** (`canvas.py:298-310`) - 원 그리기
   ```python
   def update_circle(self, new_point):
       if self.currCircle.active == False:
           self.currCircle = Circle(new_point, 5, self.color)
           self.circles.append(self.currCircle)
       else:
           dist = int(xy_euclidean_dist(self.currCircle.origin, new_point))
           self.currCircle.radius = dist
   ```

3. **`update_square(new_point)`** (`canvas.py:312-324`) - 사각형 그리기
   ```python
   def update_square(self, new_point):
       if self.currSquare.active == False:
           self.currSquare = Square(new_point, new_point, self.color)
           self.squares.append(self.currSquare)
       else:
           self.currSquare.opposite = new_point
   ```

**지우기 모드** (`canvas.py:464-498`):
```python
def erase_mode(self, position, radius):
    # 1. 선 지우기
    origin_points = []
    for origin, lines in self.lines.items():
        for point in lines.points:
            if xy_euclidean_dist(point, position) <= radius:
                origin_points.append(origin)
                break
    for origin in origin_points:
        self.lines.pop(origin)

    # 2. 원 지우기
    circles_to_keep = []
    for circle in self.circles:
        if not circle.overlaps_circle(position, radius):
            circles_to_keep.append(circle)
    self.circles = circles_to_keep

    # 3. 사각형 지우기
    squares_to_keep = []
    for square in self.squares:
        if not square.overlaps_circle(position, radius):
            squares_to_keep.append(square)
    self.squares = squares_to_keep
```

**이동 모드** (`canvas.py:402-461`):
```python
def translate_mode(self, position, radius, shift):
    if shift == (0, 0):
        return

    # 1. 선 이동
    uniqueLines = set()
    for origin, line in self.lines.items():
        for p in line.points:
            if xy_euclidean_dist(p, position) <= radius:
                uniqueLines.add(origin)
                break

    for og_point in uniqueLines:
        line = self.lines[og_point]
        translation = []
        for r, c in line.points:
            trans_r = r + shift[0]
            trans_c = c + shift[1]
            if 0 <= trans_r < self.rows and 0 <= trans_c < self.columns:
                translation.append((trans_r, trans_c))
            else:
                break

        if len(translation) == len(line.points):
            self.lines.pop(og_point)
            line.points = translation
            self.lines[line.get_origin()] = line

    # 2. 원 이동
    for circle in self.circles:
        if circle.overlaps_circle(position, radius):
            new_origin = (circle.origin[0] + shift[0],
                         circle.origin[1] + shift[1])
            circle.origin = new_origin

    # 3. 사각형 이동
    for square in self.squares:
        if square.overlaps_circle(position, radius):
            square.anchor = (square.anchor[0] + shift[0],
                           square.anchor[1] + shift[1])
            square.opposite = (square.opposite[0] + shift[0],
                             square.opposite[1] + shift[1])
```

#### 도형 클래스

##### **`Line`** (`canvas.py:500-516`)
```python
class Line():
    def __init__(self, color: Color, origin):
        self.color = color
        self.points = [origin]  # 점들의 리스트
        self.active = True      # 현재 그리는 중인지

    def get_origin(self):
        return self.points[0]
```

##### **`Circle`** (`canvas.py:518-535`)
```python
class Circle():
    def __init__(self, origin, radius: int, color: Color):
        self.origin = origin
        self.radius = radius
        self.color = color
        self.active = True

    def overlaps_circle(self, point, other_radius) -> bool:
        dist = xy_euclidean_dist(self.origin, point)
        # 두 원이 겹치는지 확인
        return max(self.radius - other_radius, 0) <= dist <= self.radius + other_radius
```

##### **`Square`** (`canvas.py:538-602`)
```python
class Square():
    def __init__(self, anchor, opposite, color: Color):
        self.anchor = anchor      # 한 꼭짓점
        self.opposite = opposite  # 대각선 꼭짓점
        self.color = color
        self.active = True

    def get_coords(self):
        """정규화된 좌표 반환 (topLeft, bottomRight)"""
        topRow = min(self.anchor[0], self.opposite[0])
        bottomRow = max(self.anchor[0], self.opposite[0])
        leftCol = min(self.anchor[1], self.opposite[1])
        rightCol = max(self.anchor[1], self.opposite[1])
        return (topRow, leftCol, bottomRow, rightCol)

    def overlaps_circle(self, point, radius) -> bool:
        """사각형이 원과 겹치는지 확인 (충돌 감지)"""
        # 알고리즘: https://stackoverflow.com/a/402010
        point_r, point_c = point
        topRow, leftCol, bottomRow, rightCol = self.get_coords()

        square_center_row = (topRow + bottomRow) // 2
        square_center_col = (leftCol + rightCol) // 2

        point_dist_r = abs(point_r - square_center_row)
        point_dist_c = abs(point_c - square_center_col)
        half_height = self.get_height() // 2
        half_width = self.get_width() // 2

        # 너무 멀면 겹치지 않음
        if point_dist_r > (half_height + radius): return False
        if point_dist_c > (half_width + radius): return False

        # 너무 가까우면 내부에 있음 (겹치지 않음)
        if point_dist_r < (half_height - radius) and \
           point_dist_c < (half_width - radius):
            return False

        # 모서리 체크
        if point_dist_r > half_width and point_dist_c > half_height:
            square_border_row_dist = abs(point_dist_r - half_height)
            square_border_col_dist = abs(point_dist_c - half_width)
            cornerDist = square_border_col_dist**2 + square_border_row_dist**2
            return cornerDist <= radius**2

        return True
```

---

### 4. util.py (유틸리티 함수)

#### **`xy_euclidean_dist(a1, a2)`** (`util.py:3-4`)
```python
def xy_euclidean_dist(a1, a2):
    """2D 유클리드 거리 계산"""
    return ((a1[0] - a2[0])**2 + (a1[1] - a2[1])**2)**0.5
```

#### **`vectorize(u, v)`** (`util.py:9-11`)
```python
def vectorize(u, v):
    """두 점 사이의 벡터 생성 (v - u)"""
    return [v[i] - u[i] for i in range(len(v))]
```

#### **`vector_magnitude(vector)`** (`util.py:13-14`)
```python
def vector_magnitude(vector):
    """벡터의 크기 계산"""
    return sum([dim**2 for dim in vector])**0.5
```

#### **`cos_angle(u, v)`** (`util.py:16-21`)
```python
def cos_angle(u, v):
    """두 벡터 사이의 코사인 각도 계산"""
    u_mag = vector_magnitude(u)
    v_mag = vector_magnitude(v)
    if u_mag == 0 or v_mag == 0:
        return 0
    return np.dot(u, v) / (u_mag * v_mag)
```

**제스처 인식에서 사용**:
- `cos_angle() > 0.7` → 두 벡터가 비슷한 방향 (손가락이 펴진 상태)
- `cos_angle() < 0` → 두 벡터가 반대 방향 (손가락이 구부러진 상태)

---

### 5. data.py (데이터 수집 도구)

#### **`record(fname)`** (`data.py:4-29`)
- 웹캠으로 비디오 녹화
- 60 FPS, MP4 형식
- 제스처 테스트 데이터 수집용

```python
def record(fname):
    cam = cv.VideoCapture(0)
    frame_width = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out = cv.VideoWriter(fname, fourcc, 60.0, (frame_width, frame_height))

    while True:
        _, img = cam.read()
        img = cv.flip(img, 1)
        out.write(img)
        cv.imshow('Recording', img)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    out.release()
    cam.release()
```

**사용법**:
```bash
python data.py --mode record --filename test.mp4
```

#### **`replay(fname)`** (`data.py:32-56`)
- 녹화된 비디오 재생
- 프레임별 디버깅 가능

---

## 제스처 인식 시스템

### MediaPipe 손 랜드마크

21개의 손 랜드마크가 감지됩니다:

```
        8 (검지 끝)
        |
    7   6   5 (검지 기저부)
        |   |
       12  10  9 (중지)
        |   |
       16  14  13 (약지)
        |   |
       20  18  17 (새끼)
        |   |
        4   3   2   1   0 (손목)
```

### 제스처 감지 알고리즘

#### 1. 벡터 생성
```python
# 손바닥 벡터 (손목 → 손가락 기저부)
palm_index_vector = vectorize(landmarks[0], landmarks[5])
palm_mid_vector = vectorize(landmarks[0], landmarks[9])
palm_ring_vector = vectorize(landmarks[0], landmarks[13])
palm_pinky_vector = vectorize(landmarks[0], landmarks[17])

# 손가락 벡터 (기저부 → 끝)
index_vector = vectorize(landmarks[6], landmarks[8])
middle_vector = vectorize(landmarks[10], landmarks[12])
ring_vector = vectorize(landmarks[14], landmarks[16])
pinky_vector = vectorize(landmarks[18], landmarks[20])
```

#### 2. 각도 계산
```python
# 코사인 값으로 각도 판단
angle = cos_angle(palm_index_vector, index_vector)

# angle > 0.7  → 손가락이 펴짐 (약 45도 이내)
# angle < 0    → 손가락이 구부러짐 (90도 이상)
```

#### 3. 제스처 판별 트리

```
시작
  │
  ├─ 검지만 펴짐? ────────────────→ HOVER
  │
  ├─ 검지+중지 펴짐? ──────────────→ DRAW
  │
  ├─ 검지+중지+약지 펴짐? ──────────→ ERASE
  │
  ├─ 검지+새끼 펴짐? ──────────────→ TRANSLATE
  │
  └─ 기타 ────────────────────────→ HOVER
```

### 스무딩 시스템

**문제**: 손떨림으로 인한 떨리는 선

**해결**: 5프레임 평균화

```python
# 매 프레임
self.translation_buffer.push_landmark(landmark_list)
average_landmark_list = self.translation_buffer.average_landmarks()
gesture = self.detect_gesture(average_landmark_list)
```

**효과**:
- 부드러운 선 그리기
- 안정적인 제스처 인식
- 약간의 지연 (5프레임 = 약 166ms @ 30fps)

---

## 캔버스 시스템

### 좌표계

**OpenCV 좌표계**:
```
(0,0) ────────→ x (column)
  │
  │
  ↓
  y (row)
```

**프로젝트 내부 표현**:
- `(row, column)` 형식 사용
- MediaPipe: `(x, y)` → 변환 → `(y, x)` = `(row, col)`

### 렌더링 파이프라인

```
프레임 입력
    ↓
배경 처리 (blackout_background)
    ↓
버튼 UI 그리기
    ↓
제스처 미리보기 (반투명 원)
    ↓
저장된 도형 렌더링
    ├─ draw_lines()
    ├─ draw_circles()
    └─ draw_squares()
    ↓
손 랜드마크 그리기
    ↓
최종 프레임 출력
```

### 충돌 감지 알고리즘

#### 원-점 충돌 (Line, Circle 지우기)
```python
dist = xy_euclidean_dist(shape_point, eraser_position)
if dist <= eraser_radius:
    delete_shape()
```

#### 원-원 충돌 (Circle 이동/지우기)
```python
dist = xy_euclidean_dist(circle1.origin, circle2.origin)
if max(r1 - r2, 0) <= dist <= r1 + r2:
    collision = True
```

#### 원-사각형 충돌 (Square 이동/지우기)
복잡한 알고리즘 사용 ([참조](https://stackoverflow.com/a/402010))

**단계**:
1. 원 중심이 사각형에서 너무 멀면 → 충돌 없음
2. 원 중심이 사각형 내부에 너무 가까우면 → 충돌 없음
3. 원이 사각형 모서리 근처면 → 모서리까지 거리 계산

```python
# 1. 너무 멀면 False
if point_dist_r > (half_height + radius): return False
if point_dist_c > (half_width + radius): return False

# 2. 너무 가까우면 False
if point_dist_r < (half_height - radius) and \
   point_dist_c < (half_width - radius):
    return False

# 3. 모서리 체크
if point_dist_r > half_width and point_dist_c > half_height:
    cornerDist = (border_col_dist**2 + border_row_dist**2)
    return cornerDist <= radius**2

return True
```

---

## 데이터 흐름

### 메인 루프 데이터 흐름

```
1. 웹캠 프레임 캡처
   │
   ├─ cv.VideoCapture(0).read()
   └─ cv.flip(frame, 1)  # 좌우 반전

2. HandDetector 처리
   │
   ├─ detect_landmarks(frame)
   │   └─ MediaPipe → 21개 랜드마크
   │
   ├─ translation_buffer.push_landmark()
   │   └─ 5프레임 버퍼에 추가
   │
   ├─ translation_buffer.average_landmarks()
   │   └─ 평균 계산 (스무딩)
   │
   ├─ detect_gesture(landmarks)
   │   └─ 벡터 각도 → Gesture
   │
   └─ get_gesture_metadata()
       └─ {gesture, fingertips, origin, radius, shift}

3. Canvas 처리
   │
   ├─ update_state(frame_shape, metadata)
   │   │
   │   ├─ 버튼 충돌 감지
   │   │   ├─ Clear 버튼 → 모두 삭제
   │   │   ├─ 색상 버튼 → self.color 변경
   │   │   └─ 도형 버튼 → self.shape 변경
   │   │
   │   └─ 제스처 처리
   │       ├─ DRAW → push_point/update_circle/update_square
   │       ├─ HOVER → end_drawing()
   │       ├─ ERASE → erase_mode()
   │       └─ TRANSLATE → translate_mode()
   │
   └─ draw_canvas(frame, metadata)
       │
       ├─ 배경 처리
       ├─ 버튼 UI
       ├─ 제스처 미리보기
       └─ 도형 렌더링

4. 최종 렌더링
   │
   ├─ detector.draw_landmarks(frame)
   │   └─ MediaPipe 손 스켈레톤
   │
   └─ cv.imshow("Airdraw", frame)

5. 키보드 입력
   │
   ├─ 'b' → 배경 전환
   └─ 'q' / ESC → 종료
```

---

## 설치 및 실행

### 1. 요구사항
- Python 3.9+
- 웹캠

### 2. 가상환경 설정
```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 3. 의존성 설치
```bash
pip install -r requirements.txt
```

**주의**: mediapipe 0.10.32에 버그가 있을 수 있습니다. 문제 발생 시:
```bash
pip uninstall mediapipe
pip install mediapipe==0.10.14
```

### 4. 실행
```bash
python airdraw.py
```

### 5. 사용법

#### 키보드 단축키
- `b` - 배경 전환 (카메라 ↔ 검은색)
- `q` 또는 `ESC` - 종료

#### 제스처 가이드

| 제스처 | 손모양 | 기능 |
|--------|--------|------|
| HOVER | 검지만 펴기 | 아무것도 안함, 커서 이동 |
| DRAW | 검지+중지 펴기 | 선/원/사각형 그리기 |
| ERASE | 검지+중지+약지 펴기 | 반경 내 도형 지우기 |
| TRANSLATE | 검지+새끼 펴기 | 반경 내 도형 이동 |

#### UI 버튼
- **Clear all**: 모든 그림 삭제
- **색상 버튼** (BLUE/GREEN/RED): 그리기 색상 변경
- **도형 버튼** (LINE/CIRCLE/SQUARE): 그리기 도형 변경

---

## 개발 가이드

### 프로젝트 구조
```
airdraw/
├── airdraw.py          # 메인 실행 파일
├── hands.py            # 손 감지 및 제스처 인식
├── canvas.py           # 캔버스 및 그리기 로직
├── util.py             # 유틸리티 함수
├── data.py             # 데이터 수집 도구
├── requirements.txt    # 의존성 목록
├── README.md          # 기본 문서
└── demo_gifs/         # 데모 GIF 이미지
```

### 새 제스처 추가하기

#### 1. `hands.py`에 제스처 정의
```python
class Gesture(Enum):
    DRAW = 'DRAW'
    HOVER = 'HOVER'
    ERASE = 'ERASE'
    TRANSLATE = 'TRANSLATE'
    NEW_GESTURE = 'NEW_GESTURE'  # 추가
```

#### 2. `detect_gesture()`에 감지 로직 추가
```python
def detect_gesture(self, landmarks, threshold=0.70):
    # ... 기존 벡터 계산 ...

    # 새 제스처 조건
    if (조건1) and (조건2):
        return Gesture.NEW_GESTURE

    # ... 기존 제스처들 ...
```

#### 3. `canvas.py`의 `update_state()`에 처리 로직 추가
```python
def update_state(self, frame_shape, data={}):
    # ... 기존 코드 ...

    elif gesture == Gesture.NEW_GESTURE:
        # 새 제스처 처리
        self.new_gesture_mode(data)
```

#### 4. `draw_canvas()`에 시각적 피드백 추가
```python
def draw_canvas(self, frame, data):
    # ... 기존 코드 ...

    elif gesture == Gesture.NEW_GESTURE:
        # 미리보기 표시
        cv.circle(img, center, radius, Color.CYAN.value, -1)
        frame = cv.addWeighted(frame, 0.4, img, 0.6, 0)
```

### 새 도형 추가하기

#### 1. `canvas.py`에 Shape 추가
```python
class Shape(Enum):
    CIRCLE = Color.BLUE
    SQUARE = Color.GRAY
    LINE = Color.GREEN
    TRIANGLE = Color.RED  # 추가
```

#### 2. 도형 클래스 구현
```python
class Triangle():
    def __init__(self, p1, p2, p3, color: Color):
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.color = color
        self.active = True

    def overlaps_circle(self, point, radius) -> bool:
        # 충돌 감지 로직 구현
        pass
```

#### 3. Canvas에 통합
```python
class Canvas():
    def __init__(self, rows, columns):
        # ... 기존 코드 ...
        self.triangles = []
        self.currTriangle = Triangle((-1, -1), (-1, -1), (-1, -1), self.color)
        self.currTriangle.active = False

    def update_triangle(self, new_point):
        # 삼각형 업데이트 로직
        pass

    def draw_triangles(self, frame):
        for triangle in self.triangles:
            pts = np.array([triangle.p1, triangle.p2, triangle.p3], np.int32)
            cv.polylines(frame, [pts], True, triangle.color.value, 3)
        return frame
```

### 디버깅 팁

#### 1. 제스처 각도 확인
```python
# hands.py의 detect_gesture()에서
if debug:
    return cos_angle(index_vector, palm_index_vector)
```

#### 2. 랜드마크 시각화
```python
# airdraw.py에서 항상 표시
detector.draw_landmarks(frame)
```

#### 3. 비디오 녹화 및 재생
```bash
# 녹화
python data.py --mode record --filename debug.mp4

# 재생 (천천히)
python data.py --mode replay --filename debug.mp4
```

#### 4. 버퍼 크기 조정
```python
# hands.py
self.translation_buffer = LandmarkBuffer(10)  # 기본 5 → 10
```

### 성능 최적화

#### 현재 병목
1. **선형 탐색**: 지우기/이동 시 모든 도형 순회 (`O(n)`)
2. **프레임 복사**: 반투명 효과를 위한 `cv.addWeighted()`

#### 최적화 방안
1. **공간 인덱싱**: Quadtree 또는 Grid 사용
   ```python
   class SpatialGrid():
       def __init__(self, rows, cols, cell_size):
           self.grid = {}  # {(grid_r, grid_c): [shapes]}

       def insert(self, shape):
           cells = self.get_cells(shape.bounds)
           for cell in cells:
               self.grid[cell].append(shape)

       def query(self, point, radius):
           cells = self.get_cells_in_radius(point, radius)
           candidates = []
           for cell in cells:
               candidates.extend(self.grid[cell])
           return candidates
   ```

2. **선 분할**: 긴 선을 여러 세그먼트로 나누기
3. **더티 플래그**: 변경된 영역만 다시 그리기

### 테스트

#### 단위 테스트 예시
```python
# test_util.py
import unittest
from util import xy_euclidean_dist, cos_angle, vectorize

class TestUtil(unittest.TestCase):
    def test_euclidean_dist(self):
        self.assertEqual(xy_euclidean_dist((0, 0), (3, 4)), 5.0)

    def test_cos_angle_parallel(self):
        u = [1, 0]
        v = [2, 0]
        self.assertAlmostEqual(cos_angle(u, v), 1.0)

    def test_cos_angle_perpendicular(self):
        u = [1, 0]
        v = [0, 1]
        self.assertAlmostEqual(cos_angle(u, v), 0.0)

if __name__ == '__main__':
    unittest.main()
```

#### 통합 테스트
```python
# test_integration.py
import cv2 as cv
from hands import HandDetector
from canvas import Canvas

def test_full_pipeline():
    # 테스트 이미지 로드
    img = cv.imread('test_hand.jpg')

    detector = HandDetector()
    canvas = Canvas(img.shape[0], img.shape[1])

    # 파이프라인 실행
    metadata = detector.get_gesture_metadata(img)
    result = canvas.update_and_draw(img, metadata)

    # 결과 검증
    assert metadata.get('gesture') is not None
    assert result.shape == img.shape
```

---

## 알려진 이슈 및 해결 방법

### 1. MediaPipe AttributeError
**증상**: `AttributeError: module 'mediapipe' has no attribute 'solutions'`

**원인**: mediapipe 0.10.32 버전 호환성 문제

**해결**:
```bash
pip uninstall mediapipe
pip install mediapipe==0.10.14
```

### 2. 손 인식 안됨
**원인**: 조명, 배경, 카메라 품질

**해결**:
- 밝은 조명 사용
- 단색 배경 권장
- 손을 카메라에 가까이
- `threshold` 값 조정 (기본 0.7 → 0.6)
  ```python
  # hands.py
  gesture = self.detect_gesture(landmark_list, threshold=0.6)
  ```

### 3. 떨리는 선
**원인**: 버퍼 크기가 너무 작음

**해결**:
```python
# hands.py
self.translation_buffer = LandmarkBuffer(10)  # 5 → 10
```

### 4. 느린 성능
**원인**: 많은 도형 렌더링

**해결**:
- 도형 개수 제한
- 해상도 낮추기
  ```python
  # airdraw.py
  cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
  cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
  ```

---

## 향후 개발 방향

### 단기 목표
- [ ] 실행 취소/다시 실행 기능
- [ ] 더 많은 색상 옵션
- [ ] 선 두께 조정
- [ ] 스크린샷 저장 기능

### 중기 목표
- [ ] 웹 애플리케이션 포팅 (WebAssembly + WebRTC)
- [ ] 멀티 터치 지원 (양손 사용)
- [ ] 텍스트 입력 기능
- [ ] 레이어 시스템

### 장기 목표
- [ ] 3D 공간 그리기
- [ ] 협업 기능 (네트워크)
- [ ] AI 도형 인식 및 정리
- [ ] VR/AR 통합

---

## 참고 자료

### 공식 문서
- [MediaPipe Hands](https://google.github.io/mediapipe/solutions/hands.html)
- [OpenCV Python Tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
- [NumPy Documentation](https://numpy.org/doc/)

### 알고리즘
- [원-사각형 충돌 감지](https://stackoverflow.com/a/402010)
- [코사인 유사도](https://en.wikipedia.org/wiki/Cosine_similarity)

### 블로그
- [프로젝트 상세 설명](https://arefmalek.github.io/blog/Airdraw/)

---

## 라이선스
이 프로젝트는 오픈소스입니다. 자세한 내용은 LICENSE.md를 참조하세요.

---

## 기여
버그 리포트 및 기능 제안은 GitHub Issues를 통해 제출해주세요.

**제작자**: arefmalek
**문서 작성일**: 2026-02-05