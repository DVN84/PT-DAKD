# ==========================================================
# App Phân Tích Báo Cáo Tài Chính với Gemini AI
# Tác giả: Streamlit Deploy Expert
# ==========================================================

import streamlit as st
import pandas as pd
import plotly.express as px
import google.generativeai as genai
from google.api_core import exceptions as gex
from io import BytesIO

# --- Cấu hình Trang và Tiêu đề ---
st.set_page_config(
    page_title="App Phân Tích Báo Cáo Tài Chính",
    layout="wide",
    page_icon="📊"
)

st.title("📈 Ứng dụng Phân Tích Báo Cáo Tài Chính Doanh nghiệp")
st.markdown("---")

# Hướng dẫn cần thiết cho người dùng
st.info("💡 **Hướng dẫn:** Vui lòng tải lên file Excel có cấu trúc 3 cột: **Chỉ tiêu**, **Năm trước**, và **Năm sau**. Đảm bảo các chỉ tiêu quan trọng (Tài sản ngắn hạn, Nợ ngắn hạn, Tổng tài sản,...) phải có mặt trong cột 'Chỉ tiêu'.")


# ==========================================================
# 1️⃣ HÀM XỬ LÝ DỮ LIỆU VÀ TÍNH TOÁN
# ==========================================================

@st.cache_data
def process_financial_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính toán tốc độ tăng trưởng, tỷ trọng cơ cấu và chuẩn hóa dữ liệu.
    
    Args:
        df: DataFrame thô từ file Excel (Chỉ tiêu, Năm trước, Năm sau).

    Returns:
        DataFrame đã xử lý với các cột tính toán.
    """
    # Đảm bảo tên cột chính xác và chuyển đổi sang số
    df.columns = ['Chỉ tiêu', 'Năm trước', 'Năm sau']
    numeric_cols = ['Năm trước', 'Năm sau']
    for col in numeric_cols:
        # Chuyển đổi sang số, thay thế giá trị không hợp lệ bằng 0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Viết hoa tất cả các chỉ tiêu để chuẩn hóa việc tìm kiếm
    df['Chỉ tiêu'] = df['Chỉ tiêu'].str.upper().str.strip()

    # --- 1. Tốc độ tăng trưởng ---
    # Thay thế giá trị Năm trước = 0 bằng một số rất nhỏ để tránh chia cho 0
    df['Tốc độ tăng trưởng (%)'] = (
        (df['Năm sau'] - df['Năm trước']) / df['Năm trước'].replace(0, 1e-9)
    ) * 100

    # --- 2. Tỷ trọng (Đối với Tổng Tài sản) ---
    try:
        # Tìm dòng chứa Tổng Tài sản
        tong_tai_san_row = df[df['Chỉ tiêu'].str.contains('TỔNG.*TÀI SẢN', regex=True, na=False)].iloc[0]
        
        tong_tai_san_N_1 = tong_tai_san_row['Năm trước'] or 1e-9
        tong_tai_san_N = tong_tai_san_row['Năm sau'] or 1e-9

        # Tính Tỷ trọng
        df['Tỷ trọng Năm trước (%)'] = (df['Năm trước'] / tong_tai_san_N_1) * 100
        df['Tỷ trọng Năm sau (%)'] = (df['Năm sau'] / tong_tai_san_N) * 100
        
    except IndexError:
        st.warning("⚠️ Không tìm thấy dòng 'TỔNG CỘNG TÀI SẢN' để tính tỷ trọng. Vui lòng kiểm tra dữ liệu.")
        df['Tỷ trọng Năm trước (%)'] = 0.0
        df['Tỷ trọng Năm sau (%)'] = 0.0

    return df

def calculate_ratios(df: pd.DataFrame):
    """Tính toán chỉ số thanh toán hiện hành."""
    tsnh_n, tsnh_n_1 = 0, 0
    no_ngan_han_N, no_ngan_han_N_1 = 0, 0
    
    try:
        # Tìm giá trị Tài sản ngắn hạn (TSNH)
        tsnh_row = df[df['Chỉ tiêu'].str.contains('TÀI SẢN NGẮN HẠN', na=False)].iloc[0]
        tsnh_n = tsnh_row['Năm sau']
        tsnh_n_1 = tsnh_row['Năm trước']
    except IndexError:
        st.warning("⚠️ Thiếu chỉ tiêu 'TÀI SẢN NGẮN HẠN'. Không thể tính chỉ số thanh toán.")

    try:
        # Tìm giá trị Nợ ngắn hạn (NNH)
        nnh_row = df[df['Chỉ tiêu'].str.contains('NỢ NGẮN HẠN', na=False)].iloc[0]
        no_ngan_han_N = nnh_row['Năm sau']
        no_ngan_han_N_1 = nnh_row['Năm trước']
    except IndexError:
        st.warning("⚠️ Thiếu chỉ tiêu 'NỢ NGẮN HẠN'. Không thể tính chỉ số thanh toán.")

    # Tính toán Hệ số thanh toán hiện hành (Tài sản ngắn hạn / Nợ ngắn hạn)
    thanh_toan_hien_hanh_N = tsnh_n / (no_ngan_han_N or 1e-9)
    thanh_toan_hien_hanh_N_1 = tsnh_n_1 / (no_ngan_han_N_1 or 1e-9)

    return {
        'Hệ số thanh toán hiện hành (Năm trước)': thanh_toan_hien_hanh_N_1,
        'Hệ số thanh toán hiện hành (Năm sau)': thanh_toan_hien_hanh_N
    }


# ==========================================================
# 2️⃣ HÀM GỌI GEMINI API
# ==========================================================
def get_ai_analysis(data_for_ai: str, api_key: str):
    """Gửi dữ liệu tổng hợp đến Gemini và nhận phản hồi phân tích."""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")

        # Prompt chi tiết cho chuyên gia tài chính
        prompt = f"""
        Bạn là chuyên gia phân tích tài chính cấp cao. Hãy đánh giá chi tiết tình hình tài chính 
        của doanh nghiệp dựa trên dữ liệu so sánh 2 năm (Năm trước và Năm sau) được cung cấp dưới đây. 
        Phân tích của bạn phải tập trung vào 3 khía cạnh chính:
        1. **Tăng trưởng & Cơ cấu:** Nhận xét về tốc độ tăng trưởng của các chỉ tiêu chính (Doanh thu, Lợi nhuận, Tài sản) và sự thay đổi trong cơ cấu Tài sản/Nguồn vốn (như tỷ trọng Tài sản ngắn hạn).
        2. **Khả năng Thanh toán:** Phân tích chỉ số thanh toán hiện hành và đánh giá rủi ro thanh khoản.
        3. **Kết luận & Khuyến nghị:** Đưa ra kết luận tổng thể về sức khỏe tài chính và đề xuất hành động (ví dụ: cần quản lý hàng tồn kho tốt hơn, hoặc tăng cường kiểm soát nợ phải thu).

        Hãy viết nhận xét của bạn thành 3-4 đoạn văn chuyên nghiệp bằng tiếng Việt.
        
        DỮ LIỆU ĐỂ PHÂN TÍCH:
        {data_for_ai}
        """

        response = model.generate_content(prompt)
        return response.text

    except gex.InvalidArgument:
        return "❌ Lỗi API: Key không hợp lệ, không tồn tại hoặc hết hạn. Vui lòng kiểm tra `GEMINI_API_KEY` trong Streamlit Secrets."
    except Exception as e:
        return f"⚠️ Lỗi khi gọi Gemini API: {e}. Vui lòng kiểm tra kết nối mạng và Key API."


# ==========================================================
# 3️⃣ GIAO DIỆN TẢI FILE VÀ XỬ LÝ CHÍNH
# ==========================================================
uploaded_file = st.file_uploader(
    "1️⃣ Tải file Excel Báo cáo Tài chính (Chỉ tiêu | Năm trước | Năm sau)",
    type=['xlsx', 'xls']
)

if uploaded_file:
    try:
        # Đọc file Excel
        df_raw = pd.read_excel(uploaded_file, header=None) # Đọc không header để tự gán lại tên cột
        df_raw.columns = ['Chỉ tiêu', 'Năm trước', 'Năm sau']
        
        # Xử lý và tính toán dữ liệu
        df_processed = process_financial_data(df_raw.copy())
        ratios = calculate_ratios(df_processed)

        # ======================================================
        # 4️⃣ HIỂN THỊ KẾT QUẢ PHÂN TÍCH
        # ======================================================
        
        st.subheader("2️⃣ Bảng Tốc độ tăng trưởng & Tỷ trọng cơ cấu")
        
        # Nút hiển thị bảng kết quả đã lấy dữ liệu
        if st.checkbox("Hiển thị Bảng Dữ liệu Cơ sở & Kết quả Phân tích", value=True):
            st.dataframe(
                df_processed.style.format({
                    'Năm trước': '{:,.0f}',
                    'Năm sau': '{:,.0f}',
                    'Tốc độ tăng trưởng (%)': '{:.2f}%',
                    'Tỷ trọng Năm trước (%)': '{:.2f}%',
                    'Tỷ trọng Năm sau (%)': '{:.2f}%'
                }),
                use_container_width=True,
                height=300
            )
        
        # --- Dashboard KPI và Chỉ số Thanh toán ---
        st.markdown("## 🧭 3️⃣ Tổng hợp Chỉ số Tài chính & Thanh khoản")
        st.divider()

        # Tạo DataFrame chứa các chỉ số để gửi cho AI
        thanh_toan_hien_hanh_N = ratios['Hệ số thanh toán hiện hành (Năm sau)']
        thanh_toan_hien_hanh_N_1 = ratios['Hệ số thanh toán hiện hành (Năm trước)']

        col_kpi_1, col_kpi_2, col_kpi_3 = st.columns(3)
        
        with col_kpi_1:
            st.metric(
                "Hệ số Thanh toán Hiện hành (Năm sau)", 
                f"{thanh_toan_hien_hanh_N:.2f}",
                delta=f"Thay đổi: {(thanh_toan_hien_hanh_N - thanh_toan_hien_hanh_N_1):.2f}"
            )

        with col_kpi_2:
            try:
                tsnh_row = df_processed[df_processed['Chỉ tiêu'].str.contains('TÀI SẢN NGẮN HẠN', na=False)].iloc[0]
                tsnh_growth = tsnh_row['Tốc độ tăng trưởng (%)']
                st.metric(
                    "Tăng trưởng Tài sản ngắn hạn",
                    f"{tsnh_growth:.2f}%",
                    delta_color="normal"
                )
            except IndexError:
                st.metric("Tăng trưởng Tài sản ngắn hạn", "N/A")

        with col_kpi_3:
            try:
                dt_row = df_processed[df_processed['Chỉ tiêu'].str.contains('DOANH THU', na=False)].iloc[0]
                dt_growth = dt_row['Tốc độ tăng trưởng (%)']
                st.metric(
                    "Tăng trưởng Doanh thu",
                    f"{dt_growth:.2f}%",
                    delta_color="normal"
                )
            except IndexError:
                st.metric("Tăng trưởng Doanh thu", "N/A")


        # --- Chuẩn bị dữ liệu cho AI ---
        data_for_ai = pd.DataFrame({
            'Chỉ tiêu': ['Toàn bộ bảng dữ liệu', 'Hệ số TT Hiện hành (Năm trước)', 'Hệ số TT Hiện hành (Năm sau)'],
            'Giá trị': [
                df_processed.to_markdown(index=False),
                f"{thanh_toan_hien_hanh_N_1:.2f}",
                f"{thanh_toan_hien_hanh_N:.2f}"
            ]
        }).to_markdown(index=False)
        
        # ======================================================
        # 5️⃣ NÚT PHÂN TÍCH AI & KẾT QUẢ
        # ======================================================
        st.markdown("---")
        if st.button("🤖 4️⃣ Yêu cầu Gemini AI Phân tích Chuyên sâu", type="primary"):
            # Lấy API Key từ Streamlit Secrets
            api_key = st.secrets.get("GEMINI_API_KEY")

            if api_key:
                with st.spinner("⏳ Đang gửi dữ liệu đến Gemini để nhận xét..."):
                    ai_result = get_ai_analysis(data_for_ai, api_key)

                    # ---------------- BIỂU ĐỒ TRỰC QUAN ----------------
                    st.markdown("## 📊 Biểu đồ Phân tích Trực quan")
                    
                    # Biểu đồ cột so sánh giá trị tuyệt đối
                    st.subheader("🔹 So sánh Giá trị tuyệt đối Năm trước - Năm sau")
                    chart_data = df_processed[['Chỉ tiêu', 'Năm trước', 'Năm sau']].set_index('Chỉ tiêu')
                    st.bar_chart(chart_data, use_container_width=True)

                    # Biểu đồ Tỷ trọng Cơ cấu
                    st.subheader("🔹 Biểu đồ Cơ cấu Tài sản Năm sau (Tỷ trọng %)")
                    # Lọc bỏ các mục TỔNG CỘNG và các chỉ tiêu có tỷ trọng 0%
                    pie_data = df_processed[
                        (~df_processed['Chỉ tiêu'].str.contains('TỔNG CỘNG', na=False)) & 
                        (df_processed['Tỷ trọng Năm sau (%)'] > 0.01)
                    ]
                    
                    if not pie_data.empty:
                        fig = px.pie(
                            pie_data, 
                            values='Tỷ trọng Năm sau (%)', 
                            names='Chỉ tiêu', 
                            title='Cơ cấu Tài sản Năm sau (%)',
                            hole=0.3
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("Không đủ dữ liệu chi tiết để vẽ biểu đồ cơ cấu.")
                        
                    # ---------------- NHẬN XÉT AI ----------------
                    st.divider()
                    st.markdown("## 🧠 Nhận xét Phân tích Chuyên sâu từ Gemini AI")
                    st.success(ai_result)
            else:
                st.error("🚫 Lỗi: Vui lòng thêm **GEMINI_API_KEY** vào Streamlit Secrets để sử dụng tính năng AI.")

    except ValueError as ve:
        st.error(f"❌ Lỗi cấu trúc dữ liệu: {ve}. Vui lòng kiểm tra lại 3 cột 'Chỉ tiêu', 'Năm trước', 'Năm sau' trong file.")
    except Exception as e:
        st.error(f"⚠️ Có lỗi xảy ra khi xử lý file: {e}")

else:
    st.image("https://placehold.co/800x200/4F46E5/FFFFFF?text=Financial+Analysis+App", use_column_width=True)
    st.markdown("---")
    st.info("📂 **Chờ đợi file:** Ứng dụng sẵn sàng. Vui lòng tải lên file Excel để bắt đầu quá trình phân tích tài chính.")
