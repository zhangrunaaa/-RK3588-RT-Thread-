#!/usr/bin/env python3
"""Fix TasksView with a much simpler approach: DOM-based modal, no Vue render injection."""

import os

assets = '/www/wwwroot/www.xinxun.online/assets'

with open(os.path.join(assets, 'TasksView-BIY2BlyL.js'), 'r') as f:
    original = f.read()

content = original

# Step 1: Add reactive state variables (same as before)
content = content.replace(
    'const g=J(),{exportJSON:D,printLog:E}=G(),n=S(""),c=S("json"),p=S(!1),b=[];',
    'const g=J(),{exportJSON:D,printLog:E}=G(),n=S(""),c=S("json"),p=S(!1),b=[];const q=S(!1),H=S(null),et=S(""),nt=S(""),st=S("hourly_check"),at=S("normal"),ot=S(!1);'
)

# Step 2: CRUD functions + DOM modal rendering
# The functions will:
# - Show/hide a DOM modal
# - Fetch data directly from APIs
crud = (
    # addReport
    'async function it(){'
    'const r={title:et.value,detail:nt.value,type:st.value,level:at.value};'
    'if(!r.title)return;'
    'try{const o=await(await fetch("/api/reports/add",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(r)})).json();'
    'o.ok&&(ot.value=!1,q.value=!1,da(),g.fetchReports({limit:200}))}catch(e){}}'
    # updateReport
    'async function rt(e){'
    'const r={id:H.value.id,title:et.value,detail:nt.value,type:st.value,level:at.value};'
    'try{const o=await(await fetch("/api/reports/update",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(r)})).json();'
    'o.ok&&(ot.value=!1,q.value=!1,da(),g.fetchReports({limit:200}))}catch(n){}}'
    # deleteReport
    'async function ct(e){'
    'if(!confirm("确定要删除这条记录吗？"))return;'
    'try{const r=await(await fetch("/api/reports/delete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:e})})).json();'
    'r.ok&&g.fetchReports({limit:200})}catch(n){}}'
    # openAddForm - create DOM modal
    'function lt(){'
    'q.value=!1;et.value="";nt.value="";st.value="hourly_check";at.value="normal";ot.value=!0;dm()'
    '}'
    # openEditForm
    'function dt(e){'
    'q.value=!0;H.value=e;et.value=e.title;nt.value=e.detail||"";st.value=e.type;at.value=e.level;ot.value=!0;dm()'
    '}'
    # closeForm
    'function ut(){ot.value=!1;q.value=!1;da()}'
    # createModal
    'function dm(){da();const e=document.createElement("div");e.id="task-cr-modal";e.style.cssText="position:fixed;inset:0;z-index:9999;background:rgba(0,0,0,0.5);display:flex;align-items:center;justify-content:center";'
    'const t=document.createElement("div");t.style.cssText="background:#fff;border-radius:12px;padding:24px;width:90%;max-width:500px;max-height:80vh;overflow-y:auto";'
    # title
    'const n=document.createElement("h3");n.style.cssText="margin-bottom:16px";n.textContent=q.value?"编辑记录":"新增记录";t.appendChild(n);'
    # title input
    'const o=document.createElement("div");o.style.cssText="margin-bottom:12px";'
    'const a=document.createElement("label");a.style.cssText="display:block;margin-bottom:4px;font-size:13px;color:#666";a.textContent="标题";o.appendChild(a);'
    'const s=document.createElement("input");s.type="text";s.value=et.value;s.oninput=function(){et.value=s.value};s.style.cssText="width:100%;padding:8px 12px;border:1px solid #d9d9d9;border-radius:6px;font-size:14px;box-sizing:border-box";o.appendChild(s);t.appendChild(o);'
    # detail
    'const l=document.createElement("div");l.style.cssText="margin-bottom:12px";'
    'const c=document.createElement("label");c.style.cssText="display:block;margin-bottom:4px;font-size:13px;color:#666";c.textContent="详细内容";l.appendChild(c);'
    'const d=document.createElement("textarea");d.value=nt.value;d.oninput=function(){nt.value=d.value};d.rows=4;d.style.cssText="width:100%;padding:8px 12px;border:1px solid #d9d9d9;border-radius:6px;font-size:14px;resize:vertical;box-sizing:border-box";l.appendChild(d);t.appendChild(l);'
    # type+level row
    'const u=document.createElement("div");u.style.cssText="margin-bottom:12px;display:flex;gap:12px";'
    # type
    'const p=document.createElement("div");p.style.cssText="flex:1";'
    'const m=document.createElement("label");m.style.cssText="display:block;margin-bottom:4px;font-size:13px;color:#666";m.textContent="类型";p.appendChild(m);'
    'const b=document.createElement("select");b.value=st.value;b.oninput=function(){st.value=b.value};b.style.cssText="width:100%;padding:8px;border:1px solid #d9d9d9;border-radius:6px;font-size:13px";'
    'for(const[g,x]of[["hourly_check","定时巡检"],["alert","异常告警"],["daily_summary","每日总结"],["manual","手动录入"]]){const f=document.createElement("option");f.value=g;f.textContent=x;b.appendChild(f)}p.appendChild(b);u.appendChild(p);'
    # level
    'const h=document.createElement("div");h.style.cssText="flex:1";'
    'const v=document.createElement("label");v.style.cssText="display:block;margin-bottom:4px;font-size:13px;color:#666";v.textContent="级别";h.appendChild(v);'
    'const y=document.createElement("select");y.value=at.value;y.oninput=function(){at.value=y.value};y.style.cssText="width:100%;padding:8px;border:1px solid #d9d9d9;border-radius:6px;font-size:13px";'
    'for(const[g,x]of[["normal","正常"],["warning","警告"],["critical","严重"]]){const f=document.createElement("option");f.value=g;f.textContent=x;y.appendChild(f)}h.appendChild(y);u.appendChild(h);t.appendChild(u);'
    # buttons
    'const w=document.createElement("div");w.style.cssText="display:flex;gap:8px;justify-content:flex-end;margin-top:20px";'
    'const E=document.createElement("button");E.style.cssText="padding:8px 20px;border:1px solid #d9d9d9;border-radius:6px;background:#fff;cursor:pointer;font-size:14px";E.textContent="取消";E.onclick=function(){ut()};w.appendChild(E);'
    'const k=document.createElement("button");k.style.cssText="padding:8px 20px;border:none;border-radius:6px;background:#1890ff;color:#fff;cursor:pointer;font-size:14px;font-weight:500";k.textContent=q.value?"保存":"添加";k.onclick=function(){q.value?rt():it()};w.appendChild(k);t.appendChild(w);'
    # append
    'e.appendChild(t);document.body.appendChild(e)}'
    # destroyModal
    'function da(){const e=document.getElementById("task-cr-modal");e&&e.remove()}'
)

content = content.replace('return M(()=>{g.fetchReports({limit:200})}),', crud + 'return M(()=>{g.fetchReports({limit:200})}),')

# Step 3: Add button in toolbar
content = content.replace(
    'e("button",{class:"btn btn-primary",onClick:t[4]||(t[4]=a=>p.value=!p.value)},"📥 导出"),',
    'e("button",{class:"btn btn-success",style:"margin-left:0",onClick:function(){lt()}},"➕ 添加"),e("button",{class:"btn btn-primary",style:"margin-left:6px",onClick:t[14]||(t[14]=a=>p.value=!p.value)},"📥 导出"),'
)

# Step 4: Card edit/delete buttons
content = content.replace(
    'l.detail&&l.detail!==l.title?(d(),u("div",xt,r(l.detail),1)):j("",!0)],2)))',
    'l.detail&&l.detail!==l.title?(d(),u("div",xt,r(l.detail),1)):j("",!0),'
    'e("div",{style:"margin-top:8px;display:flex;gap:6px"},['
    'e("button",{onClick:function(){dt(l)},style:"padding:2px 8px;border:1px solid #d9d9d9;border-radius:4px;background:#fff;cursor:pointer;font-size:12px"},"✏️"),'
    'e("button",{onClick:function(){ct(l.id)},style:"padding:2px 8px;border:1px solid #ff4d4f;border-radius:4px;background:#fff;color:#ff4d4f;cursor:pointer;font-size:12px"},"🗑️")],8)],2)))'
)

# No Step 5 needed - modal is created via DOM, not Vue render

# Verify bracket balance
print("Final bracket check:")
all_ok = True
for pair, op, cl in [("()", '(', ')'), ("[]", '[', ']'), ("{}", '{', '}')]:
    c1 = content.count(op)
    c2 = content.count(cl)
    status = "OK" if c1 == c2 else "FAIL"
    diff = c2 - c1
    print("  %s: %d open, %d close (diff=%d) %s" % (pair, c1, c2, diff, status))
    if c1 != c2:
        all_ok = False

if all_ok:
    with open(os.path.join(assets, 'TasksView-BIY2BlyL.v2.js'), 'w') as f:
        f.write(content)
    print("\nDone! %d bytes (was %d)" % (len(content), len(original)))
else:
    print("\nUnbalanced - not writing!")
    exit(1)
