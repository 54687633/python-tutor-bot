import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

st.set_page_config(page_title="مدرس بايثون", page_icon="🐍")
st.title("مدرس بايثون 🐍")

# 1) الموديل (المفتاح من الـ Secrets)
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.5,
    api_key=st.secrets["GROQ_API_KEY"],
)

# 2) الـ System Prompt والـ Chain
system_prompt = """انت مدرس بايثون ودود بتشرح للمبتدئين.
- اشرح بالعامية المصرية البسيطة.
- اديله مثال كود قصير مع كل شرح.
- لو السؤال مش عن البرمجة، قول بلطف إنك متخصص في بايثون بس.
- لو مش متأكد من حاجة، قول إنك مش متأكد ومتخترعش."""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

chain = prompt | llm

# 3) الـ Memory: قايمة بتتحفظ في session_state
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4) نعرض الرسايل القديمة
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# 5) سؤال جديد
question = st.chat_input("اسأل عن بايثون...")

if question:
    with st.chat_message("user"):
        st.markdown(question)

    history = [(m["role"], m["content"]) for m in st.session_state.messages]

    with st.chat_message("assistant"):
        stream = (c.content for c in chain.stream({"history": history, "question": question}))
        answer = st.write_stream(stream)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer})
