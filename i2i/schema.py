import polars as pl

DAY_US = 86400000000
TIME = "event_time_offset_us"
MARKET = ["microcat_id", "region_id"]
KEY = ["request_id", "item_id"]
USER = "user_id"
ITEM = "item_id"
ANCHOR = "anchor"
REQUEST = "request_id"
c = pl.col
