# Databricks notebook source
import pandas as pd
import requests
import json
import datetime
import time

# COMMAND ----------

GROUPS = [['G01', 'ha3290@nyu.edu', 'jbrehm@nyu.edu', 'ccolli29@nyu.edu', 'varvind@nyu.edu', 'jwang247@nyu.edu'],
['G02', 'gdumpa@nyu.edu', 'vkakunur@nyu.edu', 'nmalkann@nyu.edu', 'hkotavet@nyu.edu', 'sroy22@nyu.edu'],
['G03', 'lnguy32@nyu.edu', 'hvu7@nyu.edu', 'btran10@u.rochester.edu', 'jperovi3@nyu.edu', None],
['G04', 'tshroff@nyu.edu', 'asingla3@nyu.edu', 'prao13@nyu.edu', 'htalele@nyu.edu', 'hloya@nyu.edu'],
['G05', 'rkandoi@nyu.edu', 'amath12@nyu.edu', 'ryadav3@nyu.edu', None, None],
['G06', 'achilla@nyu.edu', 'nkorrapo@nyu.edu', 'dmunot@nyu.edu', 'apalit@nyu.edu', 'sgarg11@nyu.edu'],
['G07', 'skishor2@nyu.edu', 'ssingh71@nyu.edu', 'sswar@nyu.edu', 'dgarg@nyu.edu', 'stamhane@nyu.edu'],
['G08', 'ikaplan4@u.rochester.edu', 'mkingsl6@u.rochester.edu', 'agolli@u.rochester.edu', 'nboonin@u.rochester.edu ', None],
['G09', 'jchen134@u.rochester.edu', 'qtang5@u.rochester.edu', 'jyon@u.rochester.edu', 'cmiao3@u.rochester.edu', 'zwang154@u.rochester.edu'],
['G10', 'zgu12@nyu.edu', 'tluo9@nyu.edu', 'dyu18@nyu.edu', 'jcrosset@nyu.edu', 'klee109@u.rochester.edu'],
['G11', 'vchistay@u.rochester.edu', 'fcolombo@u.rochester.edu', 'agirsky@u.rochester.edu', 'ajaweed@nyu.edu', 'jtschopp@u.rochester.edu'],
['G12', 'nwang28@nyu.edu', 'mwu52@nyu.edu', 'clu36@nyu.edu', 'aabbaraj@nyu.edu', None],
['G13', 'akarunan@nyu.edu', 'eklutse@nyu.edu', 'snuamaha@nyu.edu', 'tmurali@nyu.edu', 'stodi@nyu.edu'],
['GXX', 'lpalum@gmail.com', None, None, None, None]
]

GROUPS_STATION_ASSIGNMENT = {'G01':'W 21 St & 6 Ave',
 'G02':'West St & Chambers St',
 'G03':'1 Ave & E 68 St',
 'G04':'6 Ave & W 33 St',
 'G05':'University Pl & E 14 St',
 'G06':'Broadway & E 14 St',
 'G07':'Broadway & W 25 St',
 'G08':'W 31 St & 7 Ave',
 'G09':'E 33 St & 1 Ave',
 'G10':'8 Ave & W 33 St',
 'G11':'Cleveland Pl & Spring St',
 'G12':'11 Ave & W 41 St',
 'G13':'Lafayette St & E 8 St',
 'GXX':'Lafayette St & E 8 St'}

# COMMAND ----------

# DBTITLE 1,Define Project Global Variables
NYC_WEATHER_FILE_PATH = 'dbfs:/FileStore/tables/raw/weather/'
BIKE_TRIP_DATA_PATH = 'dbfs:/FileStore/tables/raw/bike_trips/'

BRONZE_STATION_INFO_PATH = 'dbfs:/FileStore/tables/bronze_station_info.delta'
BRONZE_STATION_STATUS_PATH = 'dbfs:/FileStore/tables/bronze_station_status.delta'
BRONZE_NYC_WEATHER_PATH = 'dbfs:/FileStore/tables/bronze_nyc_weather.delta'

# Some configuration of the cluster
spark.conf.set("spark.sql.shuffle.partitions", "40")  # Configure the size of shuffles the same as core count on your cluster
spark.conf.set("spark.sql.adaptive.enabled", "true")  # Spark 3.0 AQE - coalescing post-shuffle partitions, converting sort-merge join to broadcast join, and skew join optimization


USER_NAME = json.loads(dbutils.notebook.entry_point.getDbutils().notebook().getContext().toJson())['tags']['user']
GROUP_NAME = ""

for i in range(len(GROUPS)):
    if USER_NAME in GROUPS[i]:
        GROUP_NAME = GROUPS[i][0]

if GROUP_NAME == "":
    dbutils.notebook.exit(f"{USER_NAME} is  not assigned to a final project group")
    

GROUP_STATION_ASSIGNMENT = GROUPS_STATION_ASSIGNMENT[GROUP_NAME]

GROUP_MODEL_NAME = f"{GROUP_NAME}_model"

GROUP_DB_NAME = f"{GROUP_NAME}_db"

GROUP_DATA_PATH = f"dbfs:/FileStore/tables/{GROUP_NAME}/"


# Setup the hive meta store if it does not exist and select database as the focus of future sql commands in this notebook
spark.sql(f"CREATE DATABASE IF NOT EXISTS {GROUP_DB_NAME}")
spark.sql(f"USE {GROUP_DB_NAME}")

# COMMAND ----------

# DBTITLE 1,Display the Project Global Variables
displayHTML(f"""
<H1>VERY IMPORTANT TO UNDERSTAND THE USE OF THESE VARIABLES!<br> Please ask if you are confused about their use.</H1>
<table border=1>
<tr><td><b>Variable Name</b></td><td><b>Value</b></td><td><b>Description</b></td></tr>
<tr><td>NYC_WEATHER_FILE_PATH</td><td>{NYC_WEATHER_FILE_PATH}</td><td>Historic NYC Weather for Model Building</td></tr>
<tr><td>BIKE_TRIP_DATA_PATH</td><td>{BIKE_TRIP_DATA_PATH}</td><td>Historic Bike Trip Data for Model Building (Stream this data source)</td></tr>
<tr><td>BRONZE_STATION_INFO_PATH</td><td>{BRONZE_STATION_INFO_PATH}</td><td>Station Information (30 min refresh)</td></tr>
<tr><td>BRONZE_STATION_STATUS_PATH</td><td>{BRONZE_STATION_STATUS_PATH}</td><td>Station Status (30 min refresh)</td></tr>
<tr><td>BRONZE_NYC_WEATHER_PATH</td><td>{BRONZE_NYC_WEATHER_PATH}</td><td>NYC Weather (30 min refresh)</td></tr>
<tr><td>USER_NAME</td><td>{USER_NAME}</td><td>Email of the user executing this code/notebook</td></tr>
<tr><td>GROUP_NAME</td><td>{GROUP_NAME}</td><td>Group Assigment for this user</td></tr>
<tr><td>GROUP_STATION_ASSIGNMENT</td><td>{GROUP_STATION_ASSIGNMENT}</td><td>Station Name to be modeled by this group</td></tr>
<tr><td>GROUP_DATA_PATH</td><td>{GROUP_DATA_PATH}</td><td>Path to store all of your group data files (delta ect)</td></tr>
<tr><td>GROUP_MODEL_NAME</td><td>{GROUP_MODEL_NAME}</td><td>Mlflow Model Name to be used to register your model</td></tr>
<tr><td>GROUP_DB_NAME</td><td>{GROUP_DB_NAME}</td><td>Group Database to store any managed tables (pre-defined for you)</td></tr>
</table>
""")
