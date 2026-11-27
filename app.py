import pickle
import numpy as np
import openpyxl  # pandas 엑셀 읽기 지원용
import pandas as pd
import streamlit as st
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table

# 페이지 기본 설정
st.set_page_config(
    page_title="지하철 사람 지옥 피하기", page_icon="🚇", layout="centered"
)


# 1. 데이터 및 모델 불러오기 (속도 향상을 위해 캐싱 사용)
@st.cache_data
def load_data():
    df = pd.read_excel("04_서울교통공사_지하철_역별_월별_승하차인원.xlsx")
    # 호선별 중복 역명 제거 후 고유역번호 매핑 테이블 생성
    station_df = (
        df[["호선", "역명", "고유역번호"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    return station_df


@st.cache_resource
def load_model():
    with open("subway_model.pkcls", "rb") as f:
        model = pickle.load(f)
    return model


# 앱 제목 및 안내 문구
st.title("🚇 지하철 사람 지옥 피하기")
st.markdown(
    "호선과 역을 선택하면 **AI 모델(Orange3)**이 월별 예상 승하차 인원과 혼잡도를 알려줍니다!"
)
st.divider()

# 데이터와 모델 로드 실행
try:
    station_df = load_data()
    model = load_model()
except FileNotFoundError as e:
    st.error(
        f"❌ 파일을 찾을 수 없습니다: {e.filename}\n\n`app.py`와 같은 폴더에 데이터와 모델 파일이 있는지 확인해주세요."
    )
    st.stop()
except Exception as e:
    st.error(f"❌ 파일 로딩 중 오류가 발생했습니다: {e}")
    st.stop()

# 2. 사용자 입력 구역 (깔끔한 2단 컬럼 배치)
st.subheader("📍 어디로 이동하시나요?")
col1, col2 = st.columns(2)

with col1:
    # 호선 선택 (1호선, 2호선 등 데이터에 있는 호선 목록)
    line_list = sorted(station_df["호선"].unique().tolist())
    selected_line = st.selectbox("1️⃣ 호선을 선택하세요", line_list)

with col2:
    # 선택한 호선에 속한 역명만 필터링
    filtered_stations = station_df[station_df["호선"] == selected_line]
    station_list = filtered_stations["역명"].tolist()
    selected_station = st.selectbox("2️⃣ 역명을 선택하세요", station_list)

# 선택한 역에 해당하는 고유역번호 자동 추출
station_code = int(
    filtered_stations[filtered_stations["역명"] == selected_station][
        "고유역번호"
    ].values[0]
)

st.caption(
    f"ℹ️ 선택 정보: **{selected_line} {selected_station}** (고유역번호: `{station_code}`)"
)
st.write("")  # 여백

# 3. 예측 실행 버튼 및 결과 출력
if st.button("🔍 혼잡도 예측하기", type="primary", use_container_width=True):
    try:
        # Orange3 모델의 입력(Domain) 구조 확인 및 Table 생성
        # 모델에 저장된 domain이 있으면 그대로 활용하고, 없으면 직접 정의
        if hasattr(model, "domain") and model.domain is not None:
            domain = Domain(model.domain.attributes)
        else:
            line_var = DiscreteVariable("호선", values=line_list)
            code_var = ContinuousVariable("고유역번호")
            domain = Domain([line_var, code_var])

        # 입력 데이터를 Orange.data.Table 형태로 변환
        # 첫 번째 변수가 문자열(Discrete)인 경우 인덱스로 변환하여 전달
        attr_0 = domain.attributes[0]
        if attr_0.is_discrete:
            line_val = attr_0.to_val(selected_line)
        else:
            line_val = selected_line

        input_data = np.array([[line_val, float(station_code)]], dtype=object)
        orange_table = Table.from_numpy(domain, input_data)

        # 모델 예측 수행
        prediction = model(orange_table)
        predicted_passengers = int(round(float(prediction[0])))

        st.divider()
        st.subheader(
            f"📊 {selected_line} {selected_station} 예측 결과"
        )  #

        # 예측 인원수를 큰 글씨로 강조 표시
        st.metric(
            label="예상 월간 승하차 인원수",
            value=f"{predicted_passengers:,} 명",
        )

        # 4. 혼잡도 기준에 따른 상태 안내창 표시
        if predicted_passengers >= 2_000_000:
            st.error(
                "### 🚨 매우 붐빔 (혼잡)\n발 디딜 틈이 없을 수 있어요! 여유 있게 출발하거나 다른 경로를 고려해보세요."
            )
        elif predicted_passengers >= 1_000_000:
            st.warning(
                "### ⚠️ 보통 (적당함)\n이용객이 꽤 있는 편이지만 무난하게 이동할 수 있어요."
            )
        else:
            st.success(
                "### ✅ 여유로움 (안 붐빔)\n비교적 쾌적하게 지하철을 이용할 수 있는 역이에요!"
            )

    except Exception as e:
        st.error(f"예측 처리 중 오류가 발생했습니다: {e}")
        st.info(
            "💡 팁: Orange3에서 모델을 학습할 때 사용한 입력 변수(Features)의 순서가 `[호선, 고유역번호]`인지 확인해주세요."
        )