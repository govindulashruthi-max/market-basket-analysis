
# Streamlit Market Basket Analysis Project
# Install libraries:
# pip install streamlit pandas mlxtend matplotlib seaborn

import streamlit as st
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------
# Streamlit Title
# ---------------------------------

st.title("Market Basket Analysis using Apriori Algorithm")

st.write("This project finds frequent itemsets and association rules from transaction data.")

# ---------------------------------
# Sample Transaction Data
# ---------------------------------

transactions = [
    ['Milk', 'Bread', 'Butter'],
    ['Beer', 'Bread'],
    ['Milk', 'Bread', 'Butter', 'Beer'],
    ['Bread', 'Butter'],
    ['Milk', 'Bread'],
    ['Milk', 'Butter'],
    ['Beer', 'Diapers'],
    ['Milk', 'Diapers', 'Beer', 'Bread'],
    ['Milk', 'Bread', 'Diapers', 'Butter'],
    ['Bread', 'Butter']
]

# ---------------------------------
# Convert Data into Table
# ---------------------------------

te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)

df = pd.DataFrame(te_array, columns=te.columns_)

st.subheader("Transaction Data")
st.dataframe(df)

# ---------------------------------
# Apply Apriori Algorithm
# ---------------------------------

frequent_items = apriori(df, min_support=0.3, use_colnames=True)

st.subheader("Frequent Itemsets")
st.dataframe(frequent_items)

# ---------------------------------
# Generate Association Rules
# ---------------------------------

rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.6
)

st.subheader("Association Rules")

st.dataframe(
    rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
)

# ---------------------------------
# Bar Graph for Frequent Itemsets
# ---------------------------------

st.subheader("Frequent Itemsets Graph")

frequent_items['itemsets'] = frequent_items['itemsets'].apply(
    lambda x: ', '.join(list(x))
)

fig1, ax1 = plt.subplots(figsize=(10,5))

sns.barplot(
    x='itemsets',
    y='support',
    data=frequent_items,
    ax=ax1
)

ax1.set_title("Support of Frequent Itemsets")
ax1.set_xlabel("Itemsets")
ax1.set_ylabel("Support")

plt.xticks(rotation=45)

st.pyplot(fig1)

# ---------------------------------
# Scatter Plot for Rules
# ---------------------------------

st.subheader("Confidence vs Lift Graph")

fig2, ax2 = plt.subplots(figsize=(8,5))

ax2.scatter(
    rules['confidence'],
    rules['lift'],
    s=100
)

ax2.set_title("Confidence vs Lift")
ax2.set_xlabel("Confidence")
ax2.set_ylabel("Lift")

ax2.grid(True)

st.pyplot(fig2)