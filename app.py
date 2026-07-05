import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Student Productivity EDA", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp { background-color: #f5f7fa; color: #1a1a2e; }
    [data-testid="stSidebar"] { background-color: #eef1f8; border-right: 1px solid #dde2ef; }
    [data-testid="stSidebar"] * { color: #2c3060 !important; }
    .kpi-card {
        background: #ffffff; border: 1px solid #dde2ef;
        border-top: 4px solid #5b6af0; border-radius: 12px;
        padding: 16px 18px; text-align: center;
        box-shadow: 0 2px 10px rgba(91,106,240,0.08);
    }
    .kpi-value { font-size: 1.75rem; font-weight: 800; color: #5b6af0; margin: 0; }
    .kpi-label { font-size: 0.72rem; color: #6b7280; margin-top: 4px;
                 letter-spacing: 0.5px; text-transform: uppercase; }
    .section-header {
        font-size: 1.2rem; font-weight: 700; color: #2c3060;
        border-left: 4px solid #5b6af0; padding-left: 10px;
        margin: 22px 0 14px 0;
    }
    .stTabs [data-baseweb="tab"] { color: #6b7280; font-weight: 500; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #5b6af0; font-weight: 700; }
    h1, h2, h3 { color: #2c3060; }
</style>
""", unsafe_allow_html=True)

COLORS = ['#5b6af0','#f0834a','#2ecc71','#e74c3c','#9b59b6']
GENDER_PALETTE = {'Male':'#5b6af0','Female':'#f0834a','Other':'#2ecc71'}
PT = 'plotly_white'

@st.cache_data
def load_data():
    df = pd.read_csv('Student_Productivity_Dataset-selected-columns.csv')
    num_cols = [c for c in df.select_dtypes(include='number').columns if c != 'Student_ID']
    for col in num_cols:
        df[col].fillna(df[col].median(), inplace=True)
    df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)
    df['Age'] = df['Age'].fillna(df['Age'].median()).astype(int)

    df['Productivity_Score'] = (
        df['Study_Hours_Per_Day'] * 0.3 +
        df['Attendance_Percentage'] * 0.02 +
        df['Assignments_Completed'] * 0.02 +
        df['Class_Participation_Score'] * 0.5 +
        df['Sleep_Hours_Per_Night'] * 0.2 -
        df['Social_Media_Hours'] * 0.2 -
        df['Screen_Time_Hours'] * 0.1
    ).round(2)

    df['Study_Category'] = pd.cut(df['Study_Hours_Per_Day'],
        bins=[0,2,4,6,10], labels=['Low (0-2h)','Moderate (2-4h)','High (4-6h)','Very High (6h+)'])
    df['Sleep_Category'] = pd.cut(df['Sleep_Hours_Per_Night'],
        bins=[0,5,7,9,12], labels=['Deprived (<5h)','Adequate (5-7h)','Good (7-9h)','Oversleep (9h+)'])
    return df

df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Student Productivity")
    st.markdown("**EDA Dashboard**")
    st.markdown("---")
    st.markdown("### 🔎 Filters")
    gender_filter = st.multiselect("Gender", df['Gender'].unique().tolist(),
                                   default=df['Gender'].unique().tolist())
    age_filter = st.multiselect("Age", sorted(df['Age'].unique().tolist()),
                                default=sorted(df['Age'].unique().tolist()))
    study_filter = st.multiselect("Study Category",
                                  df['Study_Category'].cat.categories.tolist(),
                                  default=df['Study_Category'].cat.categories.tolist())
    st.markdown("---")
    st.markdown("**📊 Dataset:** Student Productivity")
    st.markdown("**🗃️ Rows:** 10,000 | **Cols:** 10")
    st.markdown("**👤 Genders:** Male · Female · Other")

fdf = df[
    df['Gender'].isin(gender_filter) &
    df['Age'].isin(age_filter) &
    df['Study_Category'].isin(study_filter)
]
if fdf.empty:
    st.warning("⚠️ No data for selected filters. Please adjust.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("<h1 style='color:#5b6af0;'>🎓 Student Productivity — EDA Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#6b7280;'>Analyzing study habits, sleep patterns, screen time, social media usage & academic performance across 10,000 students.</p>", unsafe_allow_html=True)
st.markdown("---")

# ── KPIs ──────────────────────────────────────────────────────────────────────
k1,k2,k3,k4,k5,k6 = st.columns(6)
kpis = [
    (f"{len(fdf):,}", "Students"),
    (f"{fdf['Study_Hours_Per_Day'].mean():.1f} hrs", "Avg Study/Day"),
    (f"{fdf['Sleep_Hours_Per_Night'].mean():.1f} hrs", "Avg Sleep/Night"),
    (f"{fdf['Screen_Time_Hours'].mean():.1f} hrs", "Avg Screen Time"),
    (f"{fdf['Attendance_Percentage'].mean():.1f}%", "Avg Attendance"),
    (f"{fdf['Assignments_Completed'].mean():.1f}%", "Avg Assignments"),
]
for col,(val,label) in zip([k1,k2,k3,k4,k5,k6],kpis):
    with col:
        st.markdown(f"""<div class='kpi-card'>
            <p class='kpi-value'>{val}</p>
            <p class='kpi-label'>{label}</p>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1,tab2,tab3,tab4,tab5 = st.tabs([
    "👤 Demographics",
    "📚 Study & Sleep",
    "📱 Screen & Social",
    "📋 Attendance & Assignments",
    "🔗 Correlations"
])

# ── Tab 1: Demographics ───────────────────────────────────────────────────────
with tab1:
    st.markdown("<div class='section-header'>Gender Distribution</div>", unsafe_allow_html=True)
    gc = fdf['Gender'].value_counts().reset_index()
    gc.columns = ['Gender','Count']
    col1,col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Pie(
            labels=gc['Gender'], values=gc['Count'],
            marker_colors=[GENDER_PALETTE.get(g,'#ccc') for g in gc['Gender']],
            hole=0.42, textinfo='label+percent+value'
        ))
        fig.update_layout(title='Gender Breakdown', template=PT, height=380,
                          paper_bgcolor='#ffffff')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(gc, x='Gender', y='Count', color='Gender',
                     color_discrete_map=GENDER_PALETTE, text='Count',
                     title='Student Count by Gender', template=PT)
        fig.update_traces(textposition='outside')
        fig.update_layout(height=380, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Age Distribution</div>", unsafe_allow_html=True)
    ac = fdf['Age'].value_counts().sort_index().reset_index()
    ac.columns = ['Age','Count']
    fig = px.bar(ac, x='Age', y='Count', color='Count',
                 color_continuous_scale='Blues', text='Count',
                 title='Students by Age', template=PT)
    fig.update_traces(textposition='outside')
    fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Avg Metrics by Gender</div>", unsafe_allow_html=True)
    gender_stats = fdf.groupby('Gender')[
        ['Study_Hours_Per_Day','Sleep_Hours_Per_Night','Screen_Time_Hours',
         'Social_Media_Hours','Attendance_Percentage','Assignments_Completed',
         'Class_Participation_Score']
    ].mean().round(2).reset_index()
    st.dataframe(gender_stats, use_container_width=True)

# ── Tab 2: Study & Sleep ──────────────────────────────────────────────────────
with tab2:
    st.markdown("<div class='section-header'>Study Hours Analysis</div>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.histogram(fdf, x='Study_Hours_Per_Day', color='Gender',
                           barmode='overlay', color_discrete_map=GENDER_PALETTE,
                           nbins=20, opacity=0.7,
                           title='Study Hours Distribution by Gender', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        sc = fdf['Study_Category'].value_counts().reset_index()
        sc.columns = ['Category','Count']
        fig = px.bar(sc, x='Category', y='Count', color='Category',
                     color_discrete_sequence=COLORS, text='Count',
                     title='Students by Study Category', template=PT)
        fig.update_traces(textposition='outside')
        fig.update_layout(height=380, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Sleep Hours Analysis</div>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.box(fdf, x='Gender', y='Sleep_Hours_Per_Night', color='Gender',
                     color_discrete_map=GENDER_PALETTE,
                     title='Sleep Hours by Gender', template=PT)
        fig.update_layout(height=380, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        slc = fdf['Sleep_Category'].value_counts().reset_index()
        slc.columns = ['Category','Count']
        fig = px.bar(slc, x='Count', y='Category', orientation='h',
                     color='Category', color_discrete_sequence=COLORS,
                     text='Count', title='Sleep Category Breakdown', template=PT)
        fig.update_traces(textposition='outside')
        fig.update_layout(height=380, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb',
                          yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Study Hours vs Productivity Score</div>", unsafe_allow_html=True)
    fig = px.scatter(fdf.sample(min(2000,len(fdf))),
                     x='Study_Hours_Per_Day', y='Productivity_Score',
                     color='Gender', color_discrete_map=GENDER_PALETTE,
                     opacity=0.5, title='Study Hours vs Productivity Score',
                     template=PT)
    fig.update_layout(height=420, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 3: Screen & Social ────────────────────────────────────────────────────
with tab3:
    st.markdown("<div class='section-header'>Screen Time vs Assignments</div>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.scatter(fdf.sample(min(2000,len(fdf))),
                         x='Screen_Time_Hours', y='Assignments_Completed',
                         color='Gender', color_discrete_map=GENDER_PALETTE,
                         opacity=0.5, title='Screen Time vs Assignments Completed', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.histogram(fdf, x='Screen_Time_Hours', color='Gender',
                           barmode='overlay', color_discrete_map=GENDER_PALETTE,
                           nbins=20, opacity=0.7,
                           title='Screen Time Distribution by Gender', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Social Media vs Study Hours</div>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.scatter(fdf.sample(min(2000,len(fdf))),
                         x='Social_Media_Hours', y='Study_Hours_Per_Day',
                         color='Gender', color_discrete_map=GENDER_PALETTE,
                         opacity=0.5, title='Social Media vs Study Hours', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.box(fdf, x='Gender', y='Social_Media_Hours', color='Gender',
                     color_discrete_map=GENDER_PALETTE,
                     title='Social Media Hours by Gender', template=PT)
        fig.update_layout(height=380, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Avg Screen & Social Media by Study Category</div>", unsafe_allow_html=True)
    sc_stats = fdf.groupby('Study_Category', observed=True)[
        ['Screen_Time_Hours','Social_Media_Hours']
    ].mean().round(2).reset_index()
    sc_melt = sc_stats.melt(id_vars='Study_Category', var_name='Metric', value_name='Hours')
    fig = px.bar(sc_melt, x='Study_Category', y='Hours', color='Metric',
                 barmode='group', color_discrete_sequence=COLORS,
                 title='Screen & Social Media by Study Category', template=PT)
    fig.update_layout(height=400, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 4: Attendance & Assignments ──────────────────────────────────────────
with tab4:
    st.markdown("<div class='section-header'>Attendance Distribution</div>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.histogram(fdf, x='Attendance_Percentage', color='Gender',
                           barmode='overlay', color_discrete_map=GENDER_PALETTE,
                           nbins=20, opacity=0.7,
                           title='Attendance % Distribution', template=PT)
        fig.add_vline(x=fdf['Attendance_Percentage'].mean(), line_dash='dash',
                      line_color='#e74c3c',
                      annotation_text=f"Mean: {fdf['Attendance_Percentage'].mean():.1f}%")
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.scatter(fdf.sample(min(2000,len(fdf))),
                         x='Attendance_Percentage', y='Assignments_Completed',
                         color='Gender', color_discrete_map=GENDER_PALETTE,
                         opacity=0.5, title='Attendance vs Assignments Completed', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Class Participation Score</div>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.violin(fdf, x='Gender', y='Class_Participation_Score', color='Gender',
                        box=True, color_discrete_map=GENDER_PALETTE,
                        title='Class Participation Score by Gender', template=PT)
        fig.update_layout(height=380, showlegend=False,
                          paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.scatter(fdf.sample(min(2000,len(fdf))),
                         x='Class_Participation_Score', y='Assignments_Completed',
                         color='Gender', color_discrete_map=GENDER_PALETTE,
                         opacity=0.5, title='Participation Score vs Assignments', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Productivity Score Distribution</div>", unsafe_allow_html=True)
    fig = px.histogram(fdf, x='Productivity_Score', color='Gender',
                       barmode='overlay', color_discrete_map=GENDER_PALETTE,
                       nbins=30, opacity=0.7,
                       title='Productivity Score Distribution by Gender', template=PT)
    fig.update_layout(height=400, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 5: Correlations ───────────────────────────────────────────────────────
with tab5:
    st.markdown("<div class='section-header'>Feature Correlation Heatmap</div>", unsafe_allow_html=True)
    num_cols = ['Study_Hours_Per_Day','Sleep_Hours_Per_Night','Screen_Time_Hours',
                'Social_Media_Hours','Attendance_Percentage','Assignments_Completed',
                'Class_Participation_Score','Productivity_Score']
    corr = fdf[num_cols].corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r',
                    zmin=-1, zmax=1, title='Correlation Heatmap', template=PT)
    fig.update_layout(height=520, paper_bgcolor='#ffffff')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Key Relationships</div>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.scatter(fdf.sample(min(2000,len(fdf))),
                         x='Sleep_Hours_Per_Night', y='Productivity_Score',
                         color='Gender', color_discrete_map=GENDER_PALETTE,
                         opacity=0.5, title='Sleep Hours vs Productivity Score', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.scatter(fdf.sample(min(2000,len(fdf))),
                         x='Social_Media_Hours', y='Productivity_Score',
                         color='Gender', color_discrete_map=GENDER_PALETTE,
                         opacity=0.5, title='Social Media vs Productivity Score', template=PT)
        fig.update_layout(height=380, paper_bgcolor='#ffffff', plot_bgcolor='#f9fafb')
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("<p style='text-align:center; color:#9ca3af; font-size:0.8rem;'>"
            "Built with ❤️ using Streamlit & Plotly | Student Productivity EDA | Portfolio Project"
            "</p>", unsafe_allow_html=True)
