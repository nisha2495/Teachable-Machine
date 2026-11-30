import streamlit as st
from PIL import Image
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import io

st.set_page_config(page_title="Meri Teachable Machine", page_icon="🤖")
st.title("🤖 Meri Teachable Machine")
st.write("Apni khud ki AI banao! 2 cheezon ki photos do, AI seekh jayegi!")

# --- SIDEBAR: CLASSES ---
st.sidebar.header("1. Classes Banao")

class1_name = st.sidebar.text_input("Class 1 ka Naam", value="Bottle")
class2_name = st.sidebar.text_input("Class 2 ka Naam", value="My Cat")

st.sidebar.write(f"--- {class1_name} ki Photos ---")
class1_files = st.sidebar.file_uploader(f"{class1_name} ki 5 Photos", type=["jpg","jpeg","png"], accept_multiple_files=True, key="c1")

st.sidebar.write(f"--- {class2_name} ki Photos ---")
class2_files = st.sidebar.file_uploader(f"{class2_name} ki 5 Photos", type=["jpg","jpeg","png"], accept_multiple_files=True, key="c2")

# --- IMAGE KO NUMBER ME BADALNA ---
def image_to_numbers(image_file):
    img = Image.open(image_file).convert("RGB")
    img = img.resize((64, 64))
    arr = np.array(img).flatten() / 255.0
    return arr

# --- TRAIN BUTTON ---
if st.sidebar.button("🚀 TRAIN MODEL"):
    if len(class1_files) == 0 or len(class2_files) == 0:
        st.error("Pehle dono classes ki photos to daalo!")
    else:
        X = []
        y = []
        for f in class1_files:
            X.append(image_to_numbers(f))
            y.append(class1_name)
        for f in class2_files:
            X.append(image_to_numbers(f))
            y.append(class2_name)
        
        model = KNeighborsClassifier(n_neighbors=1)
        model.fit(X, y)
        
        st.session_state["model"] = model
        st.session_state["classes"] = [class1_name, class2_name]
        st.success("✅ TRAINING HO GAYI! Ab tum predict kar sakti ho!")

# --- TEST KARO ---
st.header("2. Test Karo")
test_file = st.file_uploader("Test ke liye 1 Photo daalo", type=["jpg","jpeg","png"])

if test_file:
    st.image(test_file, width=300, caption="Test Photo")
    
    if st.button("🔮 PREDICT KARO"):
        if "model" not in st.session_state:
            st.error("Pehle TRAIN MODEL dabao!")
        else:
            model = st.session_state["model"]
            class_names = st.session_state["classes"]
            
            # Predict
            test_numbers = image_to_numbers(test_file).reshape(1, -1)
            prediction = model.predict(test_numbers)[0]
            probabilities = model.predict_proba(test_numbers)[0]
            
            # Model ki classes ke hisab se order set karo
            # probabilities ko hamare class_names ke order me lao
            prob_dict = dict(zip(model.classes_, probabilities))
            final_probs = [prob_dict.get(c, 0) for c in class_names]
            confidence = prob_dict.get(prediction, 0) * 100

            # --- NAYA MAZEDAR RESULT ---
            st.markdown("### 🔮 AI Ka Faisla:")
            st.success(f"✅ Ye hai: **{prediction}**")

            st.markdown("### 📊 AI Kitni Sure Hai?")
            for i, name in enumerate(class_names):
                conf = final_probs[i] * 100
                st.write(f"**{name}: {conf:.1f}%**")
                st.progress(int(conf) / 100)
                if name == prediction:
                    st.caption("👆 AI ko lagta hai yehi hai!")

            if confidence > 90:
                st.balloons()
                st.markdown("### 🎉 AI 100% Sure Hai! Bilkul Pakka!")
            elif confidence > 60:
                st.markdown("### 🙂 AI Thori Sure Hai!")
            else:
                st.markdown("### 🤔 AI Confuse Ho Rahi Hai, Aur Photos Chahiye!")