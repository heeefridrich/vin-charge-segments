"""Process one Changan VIN telemetry file with the reviewed rules."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STATES = ["停车充电", "行驶", "静止未充电", "充电完成静止", "清洗剔除", "待核查"]
REASONS = ["保留", "原始字段缺项", "状态码255", "状态码0", "停车充电电流大于1A", "静止未充电电流小于负1A",
           "码1伴正车速", "码4伴正车速", "同刻工况冲突"]
INPUT_FIELDS = ["terminaltime", "soc", "speed", "totalodometer", "chargestatus", "totalvoltage",
            "totalcurrent", "minvoltagebattery", "maxvoltagebattery", "mintemperaturevalue",
            "maxtemperaturevalue", "batteryvoltage", "probetemperatures"]
OPTIONAL_LISTS = {"batteryvoltage", "probetemperatures"}
REQUIRED_MASK = sum(1 << bit for bit, name in enumerate(INPUT_FIELDS) if name not in OPTIONAL_LISTS)
ENC = "utf-8-sig"


def save(frame, path):
    frame.to_csv(path, encoding=ENC, index=False, float_format="%.8f")


def clock(second):
    return f"{second//3600:02d}:{second%3600//60:02d}:{second%60:02d}"


def local_labels(times, offset):
    if offset is None:
        return [""] * len(times)
    return [f"D{day+1:04d} {clock(second)}"
            for day, second in (divmod(int(t)+offset%86400, 86400) for t in times)]


def profile(times, state, weight):
    minute = times//60 % 1440
    first = np.minimum(weight, 60-times%60)
    seconds = np.zeros((len(STATES), 1440), dtype=np.int64)
    np.add.at(seconds, (state, minute), first)
    np.add.at(seconds, (state, (minute+1)%1440), weight-first)
    edges = np.arange(1440)*60
    def elapsed(end):
        return end//86400*60 + np.clip(end%86400-edges, 0, 60)
    span = elapsed(times[-1])-elapsed(times[0]) if len(times) else np.zeros_like(edges)
    gap = span-seconds.sum(axis=0)
    assert (gap>=0).all() and seconds.sum()==weight.sum()
    frame = pd.DataFrame({"时段起点":[clock(x) for x in edges],
                          "时段终点":[clock(x+60) for x in edges]})
    valid = seconds[:4].sum(axis=0)
    for name, values in zip(STATES+["原始采样空档","有效观测","无有效工况","统计跨度"],
                            [*seconds, gap, valid, span-valid, span]):
        frame[name+"_累计秒"] = values
        frame[name+"_每分钟平均秒"] = np.divide(60.*values, span, where=span>0,
                                             out=np.full(1440,np.nan))
    return frame


def calibrate(frame):
    def rolling(name):
        values = frame[name+"_累计秒"].to_numpy()
        return np.convolve(np.r_[values, values[:119]], np.ones(120,dtype=int), "valid")
    span = rolling("统计跨度")
    info = {}
    centers = []
    for name, optimum in [("行驶",np.min),("原始采样空档",np.max)]:
        ratio = np.divide(rolling(name), span, out=np.full(1440,np.nan), where=span>0)
        usable = ratio[span>0]
        if not len(usable) or usable.min()==usable.max():
            info["无法校时原因"] = name+"占比无可辨识极值"
            return None, info
        target = optimum(usable)
        ties = np.flatnonzero(ratio==target)*60
        start = int(ties[0])
        center = (start+3600)%86400
        info[name] = {"起点":clock(start),"终点":clock((start+7200)%86400),
                      "中心":clock(center),"占比":float(target),"并列起点":[clock(x) for x in ties]}
        centers.append(center)
    arc = (centers[1]-centers[0]+43200)%86400-43200
    info["中心间距_s"] = abs(arc)
    if abs(arc)==43200:
        info["无法校时原因"] = "两中心相隔12小时"
        return None, info
    middle = (centers[0]+arc//2)%86400
    offset = 14400-middle
    info.update({"平均中心":clock(middle),"目标":"04:00:00","偏移_s":offset})
    return offset, info


def save_complete_segments(complete, out):
    ordered = complete.sort_values("起始相对时间_s", kind="stable")
    start = ordered["起始相对时间_s"].astype("Int64")
    stop = ordered["终止相对时间_s_右端不含"].astype("Int64")
    prev_gap = start - stop.shift(1)
    next_gap = prev_gap.shift(-1)
    nearby = prev_gap.between(0, 60).fillna(False) | next_gap.between(0, 60).fillna(False)
    remove = ordered["有效覆盖_s"].le(60) & nearby
    excluded = ordered.loc[remove].assign(与前一完整段间隔_s=prev_gap[remove], 与后一完整段间隔_s=next_gap[remove],
                                        剔除原因="短间隔且短时长")
    save(excluded, out/"短间隔且短时长剔除明细.csv")
    save(ordered.loc[~remove], out/"完整观测充电段.csv")
    return len(excluded)


def charge_tables(data, raw_state, keep, times, state, weight, offset, vin, out):
    points = data.loc[keep & (raw_state==0)].copy().sort_values("terminaltime",kind="stable")
    points["terminaltime"] = points.terminaltime.astype("int64")
    points["原始数据行号"] = points.index+1
    points["充电方向电流_A"] = -points.totalcurrent
    points["充电方向功率_kW"] = -points.totalcurrent*points.totalvoltage/1000
    points["估算当地时间"] = local_labels(points.terminaltime,offset)
    samples = points.groupby("terminaltime").agg(power=("充电方向功率_kW","mean"),
                                                 power_count=("充电方向功率_kW","count"),
                                                 soc=("soc","mean"), count=("soc","size"))
    samples.loc[samples.power_count!=samples["count"],"power"] = np.nan
    idx = np.searchsorted(times,samples.index)
    t = times[idx]
    breaks = (np.diff(idx)!=1) | (np.diff(t)>60)
    starts = np.r_[0,np.flatnonzero(breaks)+1][:len(idx)]
    ends = np.r_[starts[1:],len(idx)]-1 if len(idx) else starts
    ids = np.repeat(np.arange(1,len(starts)+1),ends-starts+1)
    points.insert(0,"充电段编号",np.repeat(ids,samples["count"]))
    points.insert(0,"VIN",vin)
    save(points.rename(columns={"terminaltime":"相对时间_s","soc":"SOC_pct",
                                "totalcurrent":"原始总电流_A","totalvoltage":"包电压_V"}),
         out/"停车充电逐点明细.csv")
    first, last = idx[starts],idx[ends]
    prev,nxt = np.maximum(first-1,0),np.minimum(last+1,len(times)-1)
    left = (first>0)&(times[first]-times[prev]<=10)&np.isin(state[prev],[1,2,3])
    right = (last+1<len(times))&(times[nxt]-times[last]<=10)&np.isin(state[nxt],[1,2,3])
    stop = times[last]+weight[last]
    duration = stop-times[first]
    coverage = np.add.reduceat(weight[idx],starts)
    power = samples.power.to_numpy()
    energy = np.add.reduceat(power*weight[idx]/3600,starts)
    complete = left & right & (duration > 0) & (100 * coverage >= 85 * duration)
    soc = samples.soc.to_numpy()
    summary = pd.DataFrame({"VIN":vin,"充电段编号":np.arange(1,len(first)+1),
        "起始相对时间_s":times[first],"末条采样相对时间_s":times[last],"终止相对时间_s_右端不含":stop,
        "估算当地起始时间":local_labels(times[first],offset),"估算当地终止时间":local_labels(stop,offset),
        "起止跨度_s":duration,"起止跨度_min":duration/60,"有效覆盖_s":coverage,"段内缺测_s":duration-coverage,
        "覆盖率_pct":np.divide(100.*coverage,duration,out=np.full(len(first),np.nan),where=duration>0),
        "时间加权平均净充电功率_kW":np.divide(3600*energy,coverage,out=np.full(len(first),np.nan),where=coverage>0),
        "观测净充入电量_kWh":energy,"起始SOC_pct":soc[starts],"末条SOC_pct":soc[ends],
        "原始记录数":np.add.reduceat(samples["count"].to_numpy(),starts),"独立时间戳数":ends-starts+1,
        "起点有前态佐证":np.where(left,"是","否"),"终点有后态佐证":np.where(right,"是","否"),
        "终点紧接充电完成标志":np.where(right&(state[nxt]==3),"是","否"),"完整观测段":np.where(complete,"是","否")})
    assert coverage.sum()==weight[state==0].sum() and (coverage<=duration).all()
    save(summary,out/"全部充电段汇总.csv")
    excluded = save_complete_segments(summary.loc[complete], out)
    return len(points),len(summary),excluded,int(complete.sum())-excluded


def read_required_fields(source):
    numeric = ["terminaltime","speed","soc","totalcurrent","totalvoltage","chargestatus"]
    frames = []
    masks = []
    for chunk in pd.read_csv(source, usecols=INPUT_FIELDS, dtype=str, chunksize=40000, skip_blank_lines=False):
        mask = np.zeros(len(chunk), dtype=np.uint16)
        for bit, name in enumerate(INPUT_FIELDS):
            values = chunk[name].str.strip()
            missing = values.isna() | values.isin(["", "NaN", "nan", "NA", "N/A", "null", "NULL", "None"])
            mask |= missing.to_numpy(dtype=np.uint16) << bit
            if name in numeric:
                chunk[name] = pd.to_numeric(values.mask(missing))
        frames.append(chunk.loc[:, chunk.columns.isin(numeric)].copy())
        masks.append(mask)
    return pd.concat(frames), np.concatenate(masks)


def run(source, out):
    data, missing = read_required_fields(source)
    timestamps = data.terminaltime.dropna()
    if not np.isfinite(timestamps).all() or (timestamps%1!=0).any():
        raise ValueError("请检查非空时间戳是否为有限整秒")
    c,v,i = data.chargestatus,data.speed,data.totalcurrent
    required_missing = (missing & REQUIRED_MASK) != 0
    rule_masks = [required_missing, c==255, c==0, (c==1)&(v==0)&(i>1), (c==3)&(v==0)&(i< -1),
                  (c==1)&(v>0), (c==4)&(v>0)]
    reason = np.select(rule_masks,range(1,len(rule_masks)+1),default=0)
    raw = np.select([(c==1)&(v==0),(c==3)&(v>0),(c==3)&(v==0),(c==4)&(v==0)],range(4),default=4)
    unknown = (reason==0)&(raw==4)
    pending_times = data.loc[unknown,"terminaltime"].unique()
    pending = (reason==0)&data.terminaltime.isin(pending_times).to_numpy()
    times = np.unique(timestamps.to_numpy(dtype="int64"))
    classified = pd.DataFrame({"t":data.terminaltime,"s":raw})
    states = classified[(reason==0)&~pending].groupby("t").s.agg(["min","max"])
    conflict = states.index[states["min"]!=states["max"]]
    reason[(reason==0)&data.terminaltime.isin(conflict)] = REASONS.index("同刻工况冲突")
    keep = (reason==0)&~pending
    invalid_meter = keep & (raw==0) & ~np.isfinite(data[["totalcurrent","totalvoltage"]]).all(axis=1)
    if invalid_meter.any():
        print(f"提示：{invalid_meter.sum()} 条保留的充电记录缺少有效电流或电压，相关段的功率和电量标为空值。")
        data.loc[invalid_meter,"totalcurrent"] = data.loc[invalid_meter,"totalcurrent"].replace([np.inf,-np.inf],np.nan)
        data.loc[invalid_meter,"totalvoltage"] = data.loc[invalid_meter,"totalvoltage"].replace([np.inf,-np.inf],np.nan)
    state = states["min"].drop(conflict).reindex(times,fill_value=4).to_numpy(copy=True)
    state[np.isin(times,pending_times)] = 5
    weight = np.minimum(10,np.diff(times,append=times[-1:]))
    audit = data.loc[reason!=0].copy()
    audit.insert(0,"原始数据行号",audit.index+1)
    audit["删除原因"] = np.asarray(REASONS)[reason[reason!=0]]
    audit_masks = pd.Series(missing[reason!=0], index=audit.index)
    names = {mask: "、".join(name for bit, name in enumerate(INPUT_FIELDS) if mask & (1 << bit))
             for mask in np.unique(missing)}
    audit["缺失字段"] = audit_masks.map(names)
    save(audit,out/"删除明细.csv")
    flagged = keep & (missing != 0)
    if flagged.any():
        kept_lists = data.loc[flagged, ["terminaltime"]].copy()
        kept_lists.insert(0, "原始数据行号", kept_lists.index + 1)
        kept_lists["缺失字段"] = pd.Series(missing[flagged], index=kept_lists.index).map(names)
        save(kept_lists, out/"保留记录列表缺项明细.csv")
    count = np.bincount(reason[~pending],minlength=len(REASONS))
    save(pd.DataFrame({"原因":REASONS+["待核查"],"行数":[*count,int(pending.sum())]}),out/"清洗计数.csv")
    if pending.any():
        first_pending = True
        for chunk in pd.read_csv(source, chunksize=40000, dtype=str, keep_default_na=False, skip_blank_lines=False):
            review = chunk.loc[pending[chunk.index]].copy()
            if review.empty:
                continue
            review.insert(0,"原始数据行号",review.index+1)
            review["缺失字段"] = pd.Series(missing[review.index], index=review.index).map(names)
            review["待核查原因"] = np.where(unknown[review.index],"工况规则未覆盖","同刻另有未识别工况")
            review.to_csv(out/"待核查原始记录.csv",index=False,header=first_pending,
                          mode="w" if first_pending else "a",encoding=ENC)
            first_pending = False
    relative = profile(times,state,weight)
    save(relative,out/"相对日逐分钟.csv")
    offset,info = calibrate(relative)
    (out/"校时记录.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    chart = relative
    axis = "相对时间"
    if offset is not None:
        chart = profile(times+offset,state,weight)
        np.testing.assert_array_equal(chart.filter(like="_累计秒").sum(),relative.filter(like="_累计秒").sum())
        save(chart,out/"估算当地逐分钟.csv")
        axis = "估算当地时间"
    plt.rcParams["font.family"]="Microsoft YaHei"
    fig,ax=plt.subplots(figsize=(12,5))
    for name in [*STATES[:4],"有效观测","无有效工况"]:
        ax.stairs(chart[name+"_每分钟平均秒"],np.arange(1441)/60,baseline=None,label=name)
    ax.set(xlim=(0,24),ylim=(0,60),xlabel=axis+"（小时）",ylabel="每分钟平均时长（秒）",
           title=source.stem+" 日内工况分布",xticks=np.arange(0,25,2))
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(out/"日内分布.png",dpi=160)
    plt.close(fig)
    return charge_tables(data,raw,keep,times,state,weight,offset,source.stem,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    destination=args.output/args.source.stem
    if destination.exists():
        parser.error(f"结果目录已存在，请选择新的输出位置：{destination}")
    with TemporaryDirectory(dir=args.output) as temp:
        staged=Path(temp)/"results"
        staged.mkdir()
        counts=run(args.source,staged)
        staged.rename(destination)
    print("停车充电点、候选段、短间隔且短时长剔除段、最终完整段：",counts,"；输出目录：",destination)
