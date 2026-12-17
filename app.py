import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Music Discovery",page_icon="🎵",layout="wide")

@st.cache_data
def load_data():
    songs=pd.read_csv("songs.csv")
    scaled=pd.read_csv("scaled_features.csv")
    return songs,scaled

df,X_scaled=load_data()

# Average scaled feature values per cluster (used to describe each cluster)
centers=X_scaled.groupby(df['Cluster_Name']).mean()

def describe_cluster(name):
    row=centers.loc[name].sort_values(ascending=False)
    clean=lambda names:", ".join(n.replace("_log","") for n in names)
    return clean(row.index[:3]),clean(row.index[-3:])

def recommend_songs(song_index,n=5,same_genre=False,one_per_artist=True,min_popularity=0):
    song_cluster=df.loc[song_index,'Cluster']
    same_cluster=df[df['Cluster']==song_cluster].copy()

    # Audio similarity (the main ranking)
    similarity=cosine_similarity(X_scaled.loc[[song_index]],X_scaled.loc[same_cluster.index])[0]
    same_cluster['similarity']=similarity.round(3)

    result=same_cluster[same_cluster.index!=song_index]

    # Optional filters
    if same_genre:
        result=result[result['track_genre']==df.loc[song_index,'track_genre']]
    result=result[result['popularity']>=min_popularity]

    result=result.sort_values('similarity',ascending=False)
    result=result.drop_duplicates(subset=['track_name','artists'])
    if one_per_artist:
        result=result.drop_duplicates(subset=['artists'])

    return result[['track_name','artists','track_genre','popularity','similarity']].head(n)

st.title("🎵 Spotify Music Discovery")
st.caption("Content-based recommender:")
tab1,tab2=st.tabs(["Find similar songs","Explore clusters"])

# ---------- Tab 1: recommendations ----------
with tab1:
    query=st.text_input("Search for a song")

    if query:
        matches=df[df['track_name'].str.contains(query,case=False,na=False)].head(50)

        if matches.empty:
            st.warning("No songs found. Try a different name.")
        else:
            options={f"{row.track_name} - {row.artists}":idx for idx,row in matches.iterrows()}
            choice=st.selectbox("Select the exact song",list(options.keys()))
            n=st.slider("Number of recommendations",3,15,5)
            col1,col2,col3=st.columns(3)
            same_genre=col1.checkbox("Same genre only")
            one_per_artist=col2.checkbox("One song per artist",value=True)
            min_pop=col3.slider("Minimum popularity",0,100,0)
            if st.button("Recommend"):
                idx=options[choice]
                cluster=df.loc[idx,'Cluster_Name']
                high,low=describe_cluster(cluster)

                st.subheader(f"Cluster: {cluster}")
                st.write(f"**High in:** {high}  \n**Low in:** {low}")
                st.dataframe(recommend_songs(idx,n,same_genre,one_per_artist,min_pop),use_container_width=True,hide_index=True)
# ---------- Tab 2: cluster explorer ----------
with tab2:
    cluster=st.selectbox("Pick a cluster",sorted(df['Cluster_Name'].unique()))
    high,low=describe_cluster(cluster)

    st.write(f"**Songs in this cluster:** {(df['Cluster_Name']==cluster).sum():,}")
    st.write(f"**High in:** {high}  \n**Low in:** {low}")

    st.bar_chart(centers.loc[cluster])
    st.caption("Bars above 0 are above average for the whole dataset; below 0 are below average.")

    if st.button("Show 10 random songs from this cluster"):
        sample=df[df['Cluster_Name']==cluster].sample(10)
        st.dataframe(sample[['track_name','artists','track_genre']],use_container_width=True,hide_index=True)