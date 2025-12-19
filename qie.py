# 导入所需库：streamlit用于构建Web应用，pickle加载模型，pandas处理数据，os处理路径
import streamlit as st
import pickle
import pandas as pd
import os  

# ===================== 路径配置（核心：解决文件路径问题） =====================
# 获取当前脚本的绝对路径（避免相对路径导致的文件找不到问题）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 拼接images文件夹的绝对路径
IMAGE_DIR = os.path.join(BASE_DIR, "images")

# ===================== 页面基础设置 =====================
# 设置页面标题、图标和布局（宽屏布局）
st.set_page_config(
    page_title="企鹅分类器",
    page_icon=":penguin:",
    layout="wide",
)

# ===================== 侧边栏设置（实现多页面切换） =====================
with st.sidebar:
    # 拼接logo图片的绝对路径（注意：原拼写rigth_logo.jpg需修正为right_logo.jpg）
    logo_path = os.path.join(IMAGE_DIR, "rigth_logo.jpg")
    # 显示logo图片，设置宽度
    st.image(logo_path, width=100)
    # 侧边栏标题
    st.title("请选择页面")
    # 页面选择下拉框（隐藏标签，仅显示选项）
    page = st.selectbox("请选择页面", ["简介页面", "预测分类页面"], label_visibility='collapsed')

# ===================== 简介页面逻辑 =====================
if page == "简介页面":
    # 页面标题
    st.title("企鹅分类器:penguin:")
    # 数据集介绍标题
    st.header("数据集介绍")
    # 数据集说明文本
    st.markdown("众所周知的帕尔默企鹅数据集是用于数据探索和数据可视化的一个出色的数据集，也可以作为机器学习入门练习。"
                "该数据集是由Gorman等收集，并发布在一个名为palmerpenguins的R语言包，以对南极企鹅种类进行分类和研究。"
                "该数据集记录了344行观测数据，包含3个不同物种的企鹅：阿德利企鹅、巴布亚企鹅和帽带企鹅的各种信息。")
    # 图片展示标题
    st.header("三种企鹅的卡通图像")
    # 拼接企鹅图片的绝对路径
    penguins_img_path = os.path.join(IMAGE_DIR, "penguins.png")
    # 显示企鹅图片
    st.image(penguins_img_path)

# ===================== 预测分类页面逻辑 =====================
elif page == "预测分类页面":
    # 页面标题
    st.header("预测企鹅分类")
    # 页面说明文本
    st.markdown("这个Web应用是基于帕尔默群岛企鹅数据集构建的模型。只需输入6个信息，就可以预测企鹅的物种，使用下面的表单开始预测吧！")

    # 设置列布局：3份表单列 + 1份空列 + 2份图片列（优化页面排版）
    col_form, col_empty, col_logo = st.columns([3, 1, 2])
    
    # 表单列逻辑
    with col_form:
        # 创建用户输入表单（表单内的组件需点击提交按钮才会触发更新）
        with st.form('user_inputs'):
            # 下拉框：选择企鹅栖息的岛屿
            island = st.selectbox('企鹅栖息的岛屿', options=['托尔斯岛', '比斯科岛', '德里姆岛'])
            # 下拉框：选择性别
            sex = st.selectbox('性别', options=['雄性', '雌性'])
            # 数值输入框：喙的长度（最小值0.0）
            bill_length = st.number_input('喙的长度（毫米）', min_value=0.0)
            # 数值输入框：喙的深度
            bill_depth = st.number_input('喙的深度（毫米）', min_value=0.0)
            # 数值输入框：翅膀的长度
            flipper_length = st.number_input('翅膀的长度（毫米）', min_value=0.0)
            # 数值输入框：身体质量（最小值0.01，避免0值）
            body_mass = st.number_input('身体质量（克）', min_value=0.01)
            # 表单提交按钮
            submitted = st.form_submit_button('预测分类')

        # ---------------------- 数据预处理：分类特征转独热编码 ----------------------
        # 初始化岛屿相关的独热编码变量（对应模型训练时的特征）
        island_torgerson, island_biscoe, island_dream = 0, 0, 0
        # 根据用户选择的岛屿，设置对应变量为1（独热编码逻辑）
        if island == '比斯科岛':
            island_biscoe = 1
        elif island == '德里姆岛':
            island_dream = 1
        elif island == '托尔斯岛':
            island_torgerson = 1

        # 初始化性别相关的独热编码变量
        sex_female, sex_male = 0, 0
        # 根据用户选择的性别，设置对应变量为1
        if sex == '雌性':
            sex_female = 1
        elif sex == '雄性':
            sex_male = 1

        # 拼接预处理后的特征数据（顺序需与模型训练时的特征顺序一致）
        format_data = [bill_length, bill_depth, flipper_length, body_mass,
                       island_dream, island_torgerson, island_biscoe, sex_male,
                       sex_female]

        # ---------------------- 加载模型和映射关系 ----------------------
        # 拼接模型文件的绝对路径
        model_path = os.path.join(BASE_DIR, "rfc_model.pkl")
        # 加载训练好的随机森林模型
        with open(model_path, 'rb') as f:
            rfc_model = pickle.load(f)

        # 拼接物种映射文件的绝对路径（用于将预测编码转为物种名称）
        map_path = os.path.join(BASE_DIR, "output_uniques.pkl")
        # 加载物种映射关系
        with open(map_path, 'rb') as f:
            output_uniques_map = pickle.load(f)

        # 初始化预测结果变量（避免未定义报错）
        predict_result_species = ""
        # 当用户点击提交按钮时，执行预测逻辑
        if submitted:
            # 将特征数据转为DataFrame（需匹配模型的特征名）
            format_data_df = pd.DataFrame(data=[format_data], columns=rfc_model.feature_names_in_)
            # 使用模型预测（返回物种编码）
            predict_result_code = rfc_model.predict(format_data_df)
            # 将编码映射为具体的物种名称
            predict_result_species = output_uniques_map[predict_result_code][0]
            # 显示预测结果
            st.write(f"根据您输入的数据，预测该企鹅的物种名称是：**{predict_result_species}**")

    # 图片列逻辑
    with col_logo:
        # 未提交时，显示logo图片
        if not submitted:
            st.image(logo_path, width=300)
        # 提交后，显示对应物种的图片
        else:
            # 拼接物种图片的绝对路径（需确保图片文件名与物种名称一致）
            species_img_path = os.path.join(IMAGE_DIR, f"{predict_result_species}.png")
            st.image(species_img_path, width=300)
