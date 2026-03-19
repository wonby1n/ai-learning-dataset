import os
from ocr import IDCardProcessor


def run_test():
    print("🚀 OCR 엔진 초기화 중 (국제/국내 운전면허증)...")
    try:
        processor = IDCardProcessor()
    except Exception as e:
        print(f"❌ 초기화 오류: {e}")
        return

    # ── 1. 면허증 이미지 경로 ──────────────────────────────
    id_image_path = "fake_id.jpg"
    selfie_path = "selfie.jpg"  # 셀카 파일 (있으면 얼굴 비교 수행)

    if not os.path.exists(id_image_path):
        print(f"❌ 파일 없음: '{id_image_path}' - ai-ocr 폴더에 파일을 놓아주세요.")
        return

    # ── 2. 이미지 읽기 ────────────────────────────────────
    try:
        with open(id_image_path, "rb") as f:
            id_bytes = f.read()

        selfie_bytes = None
        if os.path.exists(selfie_path):
            with open(selfie_path, "rb") as f:
                selfie_bytes = f.read()
            print(f"✅ 셀카 파일 발견: {selfie_path}")
        else:
            print(f"ℹ️  셀카 파일 없음 ({selfie_path}) - 얼굴 비교를 건너뜁니다.")

        print(f"📸 분석 중: {id_image_path}")
        result = processor.process(id_bytes, selfie_bytes=selfie_bytes)
    except Exception as e:
        print(f"❌ 처리 오류: {e}")
        return

    # ── 3. 결과 출력 ──────────────────────────────────────
    if "error" in result:
        print(f"❌ 분석 실패: {result['error']}")
        return

    info = result.get('parsed_info', {})
    print("\n" + "=" * 40)
    if info.get("is_international"):
        print("🌐 국제운전면허증 (IDP) 분석 결과")
    else:
        print("🆔 운전면허증 분석 결과")
    print("=" * 40)
    print(f"📋 문서 유형     : {info.get('type')}")
    print(f"🌍 발급 국가     : {info.get('issuing_country')}")
    print(f"👤 이름 (한글)   : {info.get('name_ko')}")
    print(f"👤 이름 (영문)   : {info.get('name_en')}")
    print(f"🆔 면허번호      : {info.get('license_number')}")
    print(f"📅 생년월일      : {info.get('birth_date')}")
    print(f"📅 발급일        : {info.get('issue_date')}")
    print(f"📅 유효기간      : {info.get('expiry_date')}")
    print(f"🏠 주소          : {info.get('address') or '-'}")

    if result.get('face_image'):
        print(f"\n🖼️  면허증 얼굴 추출: 성공 (데이터 길이: {len(result['face_image'])})")
    else:
        print("\n⚠️  면허증 얼굴 추출: 실패 (얼굴 미감지)")

    # ── 4. 얼굴 비교 결과 ────────────────────────────────
    fc = result.get("face_comparison")
    if fc:
        print("\n" + "-" * 40)
        print("🔍 셀카 동일인 확인 결과")
        print("-" * 40)
        if "error" in fc:
            print(f"❌ 비교 실패: {fc['error']}")
        else:
            verified = fc.get("verified")
            similarity = fc.get("similarity")
            distance = fc.get("distance")
            model = fc.get("model")
            verdict = "✅ 동일인으로 판정" if verified else "❌ 다른 사람으로 판정"
            print(f"판정 결과   : {verdict}")
            print(f"유사도      : {similarity}%")
            print(f"거리(distance): {distance}  (기준: {fc.get('threshold')})")
            print(f"사용 모델   : {model}")

    print("\n--- OCR 원시 텍스트 ---")
    for idx, text in enumerate(result.get('raw_text', [])):
        print(f"[{idx + 1}] {text}")
    print("=" * 40)


if __name__ == "__main__":
    run_test()
