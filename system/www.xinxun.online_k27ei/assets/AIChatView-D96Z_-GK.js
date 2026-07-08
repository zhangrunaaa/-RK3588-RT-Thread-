import{_ as A,o as s,c as n,a as t,w as S,v as I,D as f,d as w,F as u,l as v,r as k,p as b,t as l,n as m,m as V}from"./index-CyyqklF0.js";const L={class:"guide-page"},x={class:"guide-nav"},O={class:"search-box"},Q={key:0,class:"search-results"},T={key:0,class:"search-empty"},D=["onClick"],E={class:"nav-item-icon"},J={class:"nav-item-title"},N={key:1,class:"guide-nav-list"},R=["onClick"],W={class:"nav-item-icon"},$={class:"nav-item-title"},B={class:"guide-content"},M=["id"],P={class:"section-title"},G={class:"section-body"},Y={__name:"AIChatView",setup(q){const i=k(""),p=k("overview"),c=k(!1),h=[{id:"overview",icon:"🏠",title:"系统概述",keywords:"概述 系统 介绍 功能 模块 首页",content:`智慧校园服务系统是一款基于ROS2的智能巡检机器人管理平台。

主要功能模块：
• 系统首页 — 查看运行状态、环境数据、近期工作总结
• 远程控制 — 通过键盘或触屏遥控机器人移动，查看实时视频
• 工作总结 — 记录和查看每日巡逻工作日志，支持导出
• 使用指南 — 了解系统使用方法（即当前页面）
• 自主导航 — 高德地图选点，自动规划导航路线
• 感知视图 — 查看深度相机视频画面及AI分析结果
• 机械臂 — 控制6自由度机械臂（管理员专属）
• 环境监测 — 查看传感器数据、图表趋势和巡逻日志
• 系统设置 — 配置连接参数和告警阈值（管理员专属）`},{id:"control",icon:"🎮",title:"远程控制 · 使用指南",keywords:"控制 移动 键盘 WASD 遥控 视频 实时 画面 位置 坐标",content:`【键盘操控方式】
• W / ↑ — 前进
• S / ↓ — 后退
• A / ← — 左移
• D / → — 右移
• Q — 左转
• E — 右转
• X / 空格 — 紧急停止

【速度调节】
在右侧面板拖动"速度系数"滑块，可调节机器人的移动速度范围（0.1 ~ 1.0 倍）。

【实时视频】
左侧显示机器人摄像头的实时画面（支持MJPEG/HLS格式）。
视频画面右上角会实时显示小车当前在地图中的经纬度坐标。`},{id:"patrol",icon:"📝",title:"工作总结 · 使用指南",keywords:"巡逻 日志 工作 总结 导出 记录 行动 日期",content:`【每日巡逻流程】
1. 在"工作总结"页面查看当天的巡逻日志
2. 通过"自主导航"在地图上选择目的地
3. 使用"远程控制"遥控机器人沿路线巡检
4. 环境传感器自动记录温度、湿度、TVOC、光照数据
5. 巡逻结束后，系统自动生成工作总结日志

【导出功能】
在"工作总结"页面点击"导出"按钮，支持：
• JSON 格式 — 结构化数据导出
• CSV 格式 — 表格数据导出
• 打印 — 直接打印日志内容`},{id:"nav",icon:"🧭",title:"自主导航 · 使用指南",keywords:"路径 规划 导航 地图 高德 目的地 路线 选点",content:`【自主导航功能】
在"自主导航"页面，使用高德地图进行导航：
1. 地图上会显示小车当前位置（蓝色标记）
2. 在地图上点击任意位置设置目的地（红色标记）
3. 系统自动调用高德地图API规划驾车路线
4. 规划好的路线会显示在地图上（蓝色路线）
5. 右侧面板显示路线详情：总距离、预计时间、途经道路

【操作步骤】
• 第1步：在地图上点击目标位置
• 第2步：系统自动规划最优路径
• 第3步：查看路线详情，确认后机器人按路径行驶`},{id:"perception",icon:"👁",title:"感知视图 · 使用指南",keywords:"感知 视图 深度 相机 视频 分析 AI YOLO 检测",content:`【感知视图功能】
展示深度相机的实时视频画面，并对画面进行AI分析。

【分析流程】
1. 深度相机采集RGB-D视频流
2. AI模型对每帧画面进行目标检测
3. 识别画面中的行人、车辆、障碍物等
4. 计算目标的距离、置信度
5. 生成分析报告，标注异常情况

【分析过程展示】
右侧面板逐步展示AI分析推理过程，包括目标识别、距离估算、
场景理解等步骤，让用户了解AI的判断依据。`},{id:"arm",icon:"🦾",title:"机械臂控制 · 使用指南",keywords:"机械臂 关节 夹爪 抓取 投放 归零 姿态 位姿",content:`【机械臂控制】（管理员专属功能）

• 6个关节独立控制（J1-J6），每个关节有滑块调节角度
• 夹爪开合控制，可调节夹持力大小
• 3个预设动作：归零、抓取、投放
• 实时显示末端执行器的空间位姿（X, Y, Z, Roll, Pitch, Yaw）

【使用注意事项】
• 操作前确认机械臂范围内无障碍物
• 紧急情况下点击"急停"按钮
• 预设动作执行期间请勿手动干预`},{id:"env",icon:"📊",title:"环境监测 · 使用指南",keywords:"环境 监测 传感器 温度 湿度 TVOC 光照 图表 阈值 告警 日志",content:`【传感器仪表盘】
实时显示4项环境指标：
• 温度（°C）— 环境温度
• 湿度（%）— 空气湿度
• 光照（lux）— 环境光照强度
• TVOC — 挥发性有机物浓度

【趋势图表】
每个指标都有对应的历史趋势折线图，可查看一段时间内的数据变化。

【巡逻日志】
• 传感器读数超阈值时 → 实时记录并通知（红色标记）
• 正常状态下 → 每2小时自动记录一次（蓝色标记）
• 每日24:00 → 自动生成24小时总结报告（绿色标记）
• 日志格式：日期 - 时间段 - 第N次行动 - 具体巡逻情况`},{id:"settings",icon:"⚙",title:"系统设置 · 使用指南",keywords:"设置 配置 WebSocket 视频流 阈值 管理员 角色 权限",content:`【系统设置】（管理员专属功能）

• WebSocket 配置 — 设置机器人通信的主机地址和端口号
• 视频流地址 — 配置MJPEG/HLS视频流的URL
• 告警阈值 — 设置温度、湿度、TVOC的预警值和严重值

【阈值设置说明】
• 预警阈值：当传感器值超过此值时，系统发出黄色预警
• 严重阈值：当传感器值超过此值时，系统发出红色严重告警

【角色说明】
• 管理员（admin）：拥有全部功能权限，包括机械臂控制、系统设置
• 安保员（guard）：拥有基础巡逻功能，可查看数据和执行巡逻任务`},{id:"faq",icon:"❓",title:"常见问题",keywords:"问题 故障 连接 视频 画面 传感器 数据 导出 AI 分析",content:`【Q: 机器人连接不上？】
A: 检查以下几点：
1. WebSocket服务是否启动（默认端口8000）
2. 主机地址和端口配置是否正确（在"系统设置"中查看）
3. 网络连接是否正常

【Q: 视频画面不显示？】
A: 检查视频流地址配置是否正确，确认摄像头服务已启动。

【Q: 传感器数据不更新？】
A: 系统会自动模拟数据用于演示。真实环境下需检查MQTT或WebSocket传感器数据源。

【Q: 如何导出工作总结？】
A: 在"工作总结"页面点击"导出"按钮，支持JSON、CSV和打印三种格式。

【Q: 如何在地图上规划路径？】
A: 进入"自主导航"页面，在地图上点击目的地即可自动规划路线。

【Q: AI分析结果可信吗？】
A: AI推理过程是透明可见的，每一步推理都有明确依据。如有疑问可人工复核。`}];function _(a){p.value=a;const o=document.getElementById("section-"+a);o&&o.scrollIntoView({behavior:"smooth",block:"start"})}const d=b(()=>{const a=i.value.trim().toLowerCase();return a?h.filter(o=>o.keywords.toLowerCase().includes(a)||o.title.toLowerCase().includes(a)||o.content.toLowerCase().includes(a)):[]});function y(){c.value=!0,d.value.length>0&&_(d.value[0].id)}function C(){i.value="",c.value=!1}return(a,o)=>(s(),n("div",L,[t("div",x,[o[2]||(o[2]=t("div",{class:"guide-nav-title"},"📖 使用指南",-1)),t("div",O,[S(t("input",{"onUpdate:modelValue":o[0]||(o[0]=e=>i.value=e),class:"search-input",type:"text",placeholder:"搜索关键词...",onKeydown:f(y,["enter"]),onInput:o[1]||(o[1]=e=>c.value=!!i.value.value.trim())},null,544),[[I,i.value]]),i.value?(s(),n("button",{key:0,class:"search-clear",onClick:C},"✕")):w("",!0),t("button",{class:"search-btn",onClick:y},"🔍")]),c.value&&i.value.trim()?(s(),n("div",Q,[d.value.length===0?(s(),n("div",T," 未找到匹配结果 ")):w("",!0),(s(!0),n(u,null,v(d.value,e=>(s(),n("button",{key:e.id,class:"search-result-item",onClick:r=>_(e.id)},[t("span",E,l(e.icon),1),t("span",J,l(e.title),1)],8,D))),128))])):(s(),n("div",N,[(s(),n(u,null,v(h,e=>t("button",{key:e.id,class:m(["guide-nav-item",{active:p.value===e.id}]),onClick:r=>_(e.id)},[t("span",W,l(e.icon),1),t("span",$,l(e.title),1)],10,R)),64))]))]),t("div",B,[(s(),n(u,null,v(h,e=>t("div",{key:e.id,id:"section-"+e.id,class:m(["guide-section",{"search-highlight":c.value&&d.value.some(r=>r.id===e.id)}])},[t("h2",P,l(e.icon)+" "+l(e.title),1),t("div",G,[c.value&&i.value.trim()?(s(!0),n(u,{key:0},v(e.content.split(new RegExp(`(${i.value.trim().replace(/[.*+?^${}()|[\]\\]/g,"\\$&")})`,"gi")),(r,g)=>(s(),n("span",{key:g,class:m({"highlight-match":r.toLowerCase()===i.value.trim().toLowerCase()})},l(r),3))),128)):(s(),n(u,{key:1},[V(l(e.content),1)],64))])],10,M)),64))])]))}},H=A(Y,[["__scopeId","data-v-ab4316a2"]]);export{H as default};
