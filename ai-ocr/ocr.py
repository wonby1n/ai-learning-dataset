import cv2
import numpy as np
import easyocr
import base64
import re
import os

# MediaPipe face detection
try:
    import mediapipe.solutions.face_detection as mp_face_detection
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

# DeepFace for face comparison
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False


class IDCardProcessor:
    def __init__(self):
        print("🔍 OCR 엔진 로딩 중 (국제/국내 운전면허증 최적화)...")
        self.reader = easyocr.Reader(['ko', 'en'], gpu=False)

        if MEDIAPIPE_AVAILABLE:
            try:
                self.face_detection = mp_face_detection.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=0.5
                )
            except Exception as e:
                print(f"⚠️ 얼굴 검출기 초기화 실패: {e}")
                self.face_detection = None
        else:
            self.face_detection = None

        if not DEEPFACE_AVAILABLE:
            print("⚠️ deepface 미설치 - 얼굴 비교 기능 비활성화 (pip install deepface)")

    # ──────────────────────────────────────────
    # 내부 유틸리티
    # ──────────────────────────────────────────

    def _bytes_to_image(self, image_bytes):
        nparr = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    def encode_image_to_base64(self, image_np):
        _, buffer = cv2.imencode('.jpg', image_np)
        return base64.b64encode(buffer).decode('utf-8')

    # ──────────────────────────────────────────
    # 얼굴 추출
    # ──────────────────────────────────────────

    def extract_face(self, image):
        """이미지에서 얼굴 영역을 numpy 배열로 반환합니다."""
        if image is None or self.face_detection is None:
            return None
        h, w = image.shape[:2]
        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_detection.process(rgb)
            if results.detections:
                bbox = results.detections[0].location_data.relative_bounding_box
                x = max(0, int(bbox.xmin * w))
                y = max(0, int(bbox.ymin * h))
                fw = min(w - x, int(bbox.width * w))
                fh = min(h - y, int(bbox.height * h))
                crop = image[y:y + fh, x:x + fw]
                if crop.size > 0:
                    return crop
        except Exception as e:
            print(f"⚠️ 얼굴 추출 실패: {e}")
        return None

    # ──────────────────────────────────────────
    # 얼굴 비교 (셀카 vs 면허증)
    # ──────────────────────────────────────────

    def compare_faces(self, id_face_np, selfie_np):
        """
        면허증 얼굴 이미지와 셀카 이미지를 비교합니다.

        Returns:
            dict:
                verified    - 동일인 여부 (bool)
                similarity  - 유사도 0~100 (float)
                distance    - 원시 거리값 (낮을수록 유사)
                threshold   - 동일인 판정 기준 거리
                model       - 사용된 모델명
        """
        if not DEEPFACE_AVAILABLE:
            return {"error": "deepface가 설치되지 않아 얼굴 비교를 할 수 없습니다. pip install deepface"}

        id_path = "/tmp/_id_face_cmp.jpg"
        selfie_path = "/tmp/_selfie_face_cmp.jpg"

        try:
            cv2.imwrite(id_path, id_face_np)
            cv2.imwrite(selfie_path, selfie_np)

            result = DeepFace.verify(
                img1_path=id_path,
                img2_path=selfie_path,
                model_name="VGG-Face",
                enforce_detection=False,  # 이미 크롭된 얼굴 이미지에 대한 처리
            )

            distance = result["distance"]
            threshold = result.get("threshold", 0.4)
            # distance 0 → 유사도 100%, threshold → 유사도 50% 기준 선형 환산
            similarity = max(0.0, min(100.0, (1 - distance / (threshold * 2)) * 100))

            return {
                "verified": result["verified"],
                "similarity": round(similarity, 1),
                "distance": round(distance, 4),
                "threshold": threshold,
                "model": result.get("model", "VGG-Face"),
            }
        except Exception as e:
            return {"error": f"얼굴 비교 중 오류 발생: {str(e)}"}
        finally:
            for p in (id_path, selfie_path):
                if os.path.exists(p):
                    os.remove(p)

    def compare_with_selfie(self, id_image_bytes, selfie_bytes):
        """
        면허증 이미지와 셀카 bytes를 받아 동일인 여부를 판정합니다.

        Returns:
            dict:
                verified      - 동일인 여부 (bool)
                similarity    - 유사도 0~100 (%)
                distance      - 원시 거리값
                id_face       - 면허증에서 추출한 얼굴 (base64)
                selfie_face   - 셀카에서 추출한 얼굴 (base64)
                error         - 오류 메시지 (실패 시)
        """
        id_image = self._bytes_to_image(id_image_bytes)
        selfie_image = self._bytes_to_image(selfie_bytes)

        if id_image is None:
            return {"error": "면허증 이미지를 읽을 수 없습니다."}
        if selfie_image is None:
            return {"error": "셀카 이미지를 읽을 수 없습니다."}

        # 면허증 얼굴 추출
        id_face = self.extract_face(id_image)
        if id_face is None:
            # 감지 실패 시 왼쪽 1/3 영역 사용 (국제면허증 사진 위치 대응)
            h, w = id_image.shape[:2]
            id_face = id_image[:, :w // 3]
            print("⚠️ 면허증 얼굴 자동 감지 실패 - 좌측 영역으로 대체")

        # 셀카 얼굴 추출
        selfie_face = self.extract_face(selfie_image)
        if selfie_face is None:
            selfie_face = selfie_image
            print("⚠️ 셀카 얼굴 자동 감지 실패 - 전체 이미지 사용")

        # 비교 수행
        result = self.compare_faces(id_face, selfie_face)
        result["id_face"] = self.encode_image_to_base64(id_face)
        result["selfie_face"] = self.encode_image_to_base64(selfie_face)
        return result

    # ──────────────────────────────────────────
    # 텍스트 파싱
    # ──────────────────────────────────────────

    def parse_id_info(self, text_list):
        """
        국내/국제 운전면허증 OCR 텍스트에서 구조화된 정보를 추출합니다.

        국제면허증(IDP) 표준 필드:
            1. Surname  2. Given names  3. Date & place of birth
            4a. Date of issue  4b. Date of expiry  4c. Issuing authority
            5. License number  9. Categories
        """
        info = {
            "type": "Driver's License",
            "is_international": False,
            "name_ko": "Unknown",
            "name_en": "Unknown",
            "license_number": "Unknown",
            "birth_date": "Unknown",
            "issue_date": "Unknown",
            "expiry_date": "Unknown",
            "issuing_country": "Unknown",
            "address": "",
        }

        # 패턴 정의
        license_pattern = re.compile(r'\d{2}-\d{2}-\d{6}-\d{2}')
        # YYYY.MM.DD / DD.MM.YYYY / YYYY-MM-DD 등
        date_pattern = re.compile(
            r'\d{4}[.\-/]\d{2}[.\-/]\d{2}|\d{2}[.\-/]\d{2}[.\-/]\d{4}'
        )
        # DD MMM YYYY (예: 29 AUG 2000)
        eng_date_pattern = re.compile(r'\d{1,2}\s[A-Z]{3}\s\d{4}')
        # ISO 3166-1 alpha-3 국가코드
        country_pattern = re.compile(
            r'\b(KOR|USA|JPN|CHN|GBR|FRA|DEU|AUS|CAN|ITA|ESP|NLD|BEL|SWE|NOR|DNK)\b'
        )

        address_parts = []
        dates_found = []  # 순서대로 수집 후 역할 배정

        for text in text_list:
            clean = text.strip()
            upper = clean.upper()

            # 국제면허증 감지
            if any(kw in upper for kw in ['INTERNATIONAL', 'DRIVING PERMIT', 'PERMIS DE CONDUIRE', '국제운전면허']):
                info["is_international"] = True
                info["type"] = "International Driving Permit"
                continue

            # 국가코드
            m = country_pattern.search(upper)
            if m:
                info["issuing_country"] = m.group()
                continue

            # 한국 면허번호
            m = license_pattern.search(clean)
            if m:
                info["license_number"] = m.group()
                continue

            # 숫자형 날짜 수집
            m = date_pattern.search(clean)
            if m:
                dates_found.append(m.group())
                continue

            # 영문형 날짜 수집
            m = eng_date_pattern.search(upper)
            if m:
                dates_found.append(m.group())
                continue

            # 주소
            if any(k in clean for k in ['서울', '경기', '인천', '강원', '충청', '전라', '경상', '제주', 'SEOUL', 'KOREA']):
                address_parts.append(clean)
                continue

            # 한글 이름 (2~5자)
            if info["name_ko"] == "Unknown" and re.match(r'^[가-힣]{2,5}$', clean):
                info["name_ko"] = clean
                continue

            # 영문 이름 (대문자 단어 2개 이상, 키워드 제외)
            if info["name_en"] == "Unknown" and re.match(r'^[A-Z]+(?:\s[A-Z]+)+$', upper):
                excluded = {"LICENSE", "PERMIT", "DRIVING", "INTERNATIONAL", "REPUBLIC", "KOREA"}
                if not any(kw in upper for kw in excluded):
                    info["name_en"] = upper
                    continue

        # 날짜 역할 배정 (순서: 생년월일 → 발급일 → 유효기간)
        roles = ["birth_date", "issue_date", "expiry_date"]
        for role, date_val in zip(roles, dates_found):
            info[role] = date_val

        info["address"] = " ".join(address_parts)
        return info

    # ──────────────────────────────────────────
    # 메인 처리
    # ──────────────────────────────────────────

    def process(self, image_bytes, selfie_bytes=None):
        """
        면허증 이미지를 처리합니다.

        Args:
            image_bytes  : 면허증 이미지 bytes
            selfie_bytes : 셀카 이미지 bytes (제공 시 얼굴 비교 수행)

        Returns:
            dict:
                face_image      - 면허증 얼굴 (base64, 없으면 None)
                parsed_info     - 파싱된 면허증 정보
                raw_text        - OCR 원시 텍스트 목록
                face_comparison - 셀카 비교 결과 (selfie_bytes 제공 시에만)
        """
        image = self._bytes_to_image(image_bytes)
        if image is None:
            return {"error": "이미지를 읽을 수 없습니다."}

        result_data = {
            "face_image": None,
            "parsed_info": {},
            "raw_text": [],
            "face_comparison": None,
        }

        # 1. 면허증 얼굴 추출
        face_np = self.extract_face(image)
        if face_np is not None:
            result_data["face_image"] = self.encode_image_to_base64(face_np)

        # 2. OCR
        print("📝 면허증 데이터 분석 시작...")
        ocr_results = self.reader.readtext(image)
        raw_text_list = [res[1] for res in ocr_results if res[2] > 0.3]
        result_data["raw_text"] = raw_text_list

        # 3. 텍스트 파싱
        result_data["parsed_info"] = self.parse_id_info(raw_text_list)

        # 4. 셀카 비교 (옵션)
        if selfie_bytes is not None:
            print("🔍 셀카와 면허증 얼굴 비교 중...")
            result_data["face_comparison"] = self.compare_with_selfie(image_bytes, selfie_bytes)

        return result_data
