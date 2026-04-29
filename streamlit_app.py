import streamlit as st
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from streamlit_drawable_canvas import st_canvas
from model import CNNModel


@st.cache_resource
def load_model():
    model = CNNModel()
    model.load_state_dict(torch.load('model.pth', map_location='cpu', weights_only=True))
    model.eval()
    return model


TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def preprocess_for_mnist(image_data):
    img = Image.fromarray(image_data.astype('uint8'), 'RGBA').convert('L')
    arr = np.array(img)
    arr = 255 - arr
    mask = arr > 30
    if not mask.any():
        return None, None
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    pad = 4
    rmin = max(0, rmin - pad)
    rmax = min(arr.shape[0], rmax + pad + 1)
    cmin = max(0, cmin - pad)
    cmax = min(arr.shape[1], cmax + pad + 1)
    cropped = arr[rmin:rmax, cmin:cmax]
    h, w = cropped.shape
    size = max(h, w) + 4
    square = np.zeros((size, size), dtype=np.uint8)
    y_off = (size - h) // 2
    x_off = (size - w) // 2
    square[y_off:y_off + h, x_off:x_off + w] = cropped
    sq_img = Image.fromarray(square).resize((20, 20), Image.Resampling.LANCZOS)
    final = Image.new('L', (28, 28), 0)
    final.paste(sq_img, (4, 4))
    tensor = TRANSFORM(final)
    return tensor, final


def predict_digit(tensor):
    model = load_model()
    with torch.no_grad():
        output = model(tensor.unsqueeze(0))
        probs = torch.nn.functional.softmax(output, dim=1)[0]
        pred = torch.argmax(probs).item()
        conf = probs[pred].item()
    return pred, conf, probs.numpy()


st.set_page_config(page_title="手写数字识别", page_icon="✏️", layout="wide")
st.title("✏️ 手写数字识别器")
st.markdown("---")

tab1, tab2 = st.tabs(["🖌️ 手写输入", "📁 上传图片"])

with tab1:
    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.subheader("绘制区域")
        canvas = st_canvas(
            fill_color="rgba(0,0,0,0)",
            stroke_width=16,
            stroke_color="#000000",
            background_color="#FFFFFF",
            width=280,
            height=280,
            drawing_mode="freedraw",
            key="draw_canvas",
        )
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            go_btn = st.button("识别", type="primary", use_container_width=True, key="go_draw")
        with btn_col2:
            clr_btn = st.button("清除", use_container_width=True, key="clr_draw")
        if clr_btn and 'draw_canvas' in st.session_state:
            del st.session_state['draw_canvas']
            st.rerun()

    with col_right:
        st.subheader("识别结果")
        if go_btn and canvas.image_data is not None:
            tensor, processed = preprocess_for_mnist(canvas.image_data)
            if tensor is not None:
                pred, conf, probs = predict_digit(tensor)
                st.markdown(f"### 预测: **{pred}**")
                st.progress(conf, text=f"置信度: {conf:.1%}")
                p1, p2 = st.columns(2)
                with p1:
                    st.caption("原始输入")
                    st.image(Image.fromarray(canvas.image_data.astype('uint8'), 'RGBA'), use_container_width=True)
                with p2:
                    st.caption("模型输入 (28×28)")
                    st.image(processed, use_container_width=True)
                st.markdown("#### 概率分布")
                for i in range(10):
                    lbl = f"**{i}**" if i == pred else str(i)
                    st.progress(float(probs[i]), text=f"{lbl}: {probs[i]:.1%}")
            else:
                st.warning("未检测到笔画，请重新绘制！")
        elif go_btn:
            st.warning("请先绘制数字！")
        else:
            st.info("← 在左侧画布书写数字，点击「识别」")

with tab2:
    ul, ur = st.columns([1, 1])
    with ul:
        st.subheader("上传图片")
        uploaded = st.file_uploader("选择手写数字图片", ['png', 'jpg', 'jpeg'], key="up_file")
        if uploaded is not None:
            up_img = Image.open(uploaded)
            st.image(up_img, caption="上传的图片", use_container_width=True)
        go_up = st.button("识别上传图片", type="primary", use_container_width=True, key="go_upload")
    with ur:
        st.subheader("识别结果")
        if go_up and uploaded is not None:
            up_img = Image.open(uploaded).convert('L')
            tensor, processed = preprocess_for_mnist(np.array(up_img))
            if tensor is not None:
                pred, conf, probs = predict_digit(tensor)
                st.markdown(f"### 预测: **{pred}**")
                st.progress(conf, text=f"置信度: {conf:.1%}")
                u1, u2 = st.columns(2)
                with u1:
                    st.caption("原始输入")
                    st.image(up_img, use_container_width=True)
                with u2:
                    st.caption("模型输入 (28×28)")
                    st.image(processed, use_container_width=True)
                st.markdown("#### 概率分布")
                for i in range(10):
                    lbl = f"**{i}**" if i == pred else str(i)
                    st.progress(float(probs[i]), text=f"{lbl}: {probs[i]:.1%}")
            else:
                st.warning("未检测到有效内容！")
        elif go_up:
            st.warning("请先上传图片！")
        else:
            st.info("← 上传手写数字图片，点击「识别上传图片」")

st.markdown("---")
st.caption("基于 CNN 的 MNIST 手写数字识别 | PyTorch + Streamlit")
