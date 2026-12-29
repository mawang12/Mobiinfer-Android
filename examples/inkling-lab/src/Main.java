package org.mobiinfer.inklab;

import android.app.*;
import android.content.*;
import android.database.Cursor;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.*;
import android.provider.OpenableColumns;
import android.text.InputType;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import java.io.*;
import java.util.*;

public final class Main extends Activity {
    private static final int BG=0xFF0D131D, CARD=0xFF18222F, PANEL=0xFF233244, INK=0xFFF1F5FA,
            MUTED=0xFFB1C1D1, MINT=0xFF64E5C4, LILAC=0xFFBBC6FF, RED=0xFFFFA78E;
    private final Handler main=new Handler(Looper.getMainLooper());
    private final ArrayList<View> settings=new ArrayList<>();
    private TextView state, fileLabel, result, console, chip, memory, latest;
    private ScrollView page, logPane;
    private LinearLayout body;
    private RadioGroup backend, count;
    private CheckBox chat,fa,external;
    private EditText prompt;
    private Button stop;
    private ProgressBar busy;
    private Uri model;
    private File models;
    private String name="",device,report="";
    private long started;
    private Job job;
    private int dp(int v){return Math.round(v*getResources().getDisplayMetrics().density);}
    private LinearLayout stack(boolean row){
        LinearLayout l=new LinearLayout(this);
        l.setOrientation(row?LinearLayout.HORIZONTAL:LinearLayout.VERTICAL);
        if(row)l.setGravity(Gravity.CENTER_VERTICAL);
        return l;
    }
    private <T extends View> T add(LinearLayout parent,T child,int top){
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(-1,-2);
        if(parent.getOrientation()==LinearLayout.HORIZONTAL){p.width=0;p.weight=1;}
        p.topMargin=dp(top); parent.addView(child,p);return child;
    }
    private <T extends View> T spaced(LinearLayout parent,T child){
        add(parent,child,0);
        ((LinearLayout.LayoutParams)child.getLayoutParams()).leftMargin=dp(10);
        return child;
    }
    private GradientDrawable bg(int color,int radius){
        GradientDrawable g=new GradientDrawable();g.setColor(color);g.setCornerRadius(dp(radius));return g;
    }
    private TextView label(String s,int sp,int color,boolean bold){
        TextView t=new TextView(this); t.setText(s);t.setTextSize(sp);t.setTextColor(color);
        t.setIncludeFontPadding(false);t.setLineSpacing(dp(2),1);
        if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);
        return t;
    }
    private TextView text(LinearLayout l,String s,int sp,int c,int top){return add(l,label(s,sp,c,false),top);}
    private LinearLayout card(){
        LinearLayout l=add(body,stack(false),14);
        l.setBackground(bg(CARD,18));l.setPadding(dp(16),dp(16),dp(16),dp(16));
        return l;
    }
    private Button button(String title,int color,View.OnClickListener onClick){
        Button b=new Button(this);b.setMinWidth(0);b.setMinimumWidth(0);
        b.setBackground(bg(color,12));b.setTextColor(color==PANEL?INK:BG);b.setTextSize(15);
        b.setTypeface(Typeface.DEFAULT_BOLD);b.setAllCaps(false);b.setText(title);
        b.setPadding(dp(8),dp(10),dp(8),dp(10));b.setMinHeight(dp(46));
        b.setOnClickListener(onClick);return b;
    }
    private <T extends View> T control(T v){settings.add(v);return v;}
    private CheckBox check(String t,boolean on){
        CheckBox b=control(new CheckBox(this)); b.setText(t);b.setTextSize(14);b.setTextColor(INK);b.setChecked(on);return b;
    }
    private RadioGroup radio(LinearLayout l,String... options){
        RadioGroup g=add(l,new RadioGroup(this),2);g.setOrientation(LinearLayout.HORIZONTAL);
        for(String s:options){
            RadioButton b=control(new RadioButton(this));b.setId(View.generateViewId());
            b.setText(s);b.setTextColor(INK);b.setTextSize(14);
            g.addView(b,new RadioGroup.LayoutParams(0,-2,1));
        }
        g.check(g.getChildAt(0).getId());return g;
    }
    private int selected(RadioGroup g){return g.indexOfChild(g.findViewById(g.getCheckedRadioButtonId()));}
    private void toast(String s){Toast.makeText(this,s,Toast.LENGTH_SHORT).show();}
    private ActivityManager.MemoryInfo ram(){
        ActivityManager.MemoryInfo info=new ActivityManager.MemoryInfo();
        getSystemService(ActivityManager.class).getMemoryInfo(info);return info;
    }
    private void refresh(){
        ActivityManager.MemoryInfo r=ram();
        memory.setText(String.format(Locale.ROOT,"Android %s   ·   %.1f / %.1f GiB 可用",Build.VERSION.RELEASE,r.availMem/1073741824.,r.totalMem/1073741824.));
        if(job!=null) {
            state.setText("运行中  "+(SystemClock.elapsedRealtime()-started)/1000+" s");
            main.postDelayed(this::refresh,1000);
        }
    }
    @Override public void onCreate(Bundle b){
        super.onCreate(b);
        getWindow().setDecorFitsSystemWindows(false);
        page=new ScrollView(this);page.setBackgroundColor(BG);page.setFillViewport(true);
        page.setOnApplyWindowInsetsListener((v,i)->{
            Insets p=i.getInsets(WindowInsets.Type.systemBars()|WindowInsets.Type.displayCutout()|WindowInsets.Type.ime());
            v.setPadding(p.left,p.top,p.right,p.bottom);return i;
        });
        body=stack(false);body.setPadding(dp(16),dp(20),dp(16),dp(28));
        page.addView(body);setContentView(page);
        models=getExternalFilesDir("models");
        if(models!=null) models.mkdirs();
        device=Build.MANUFACTURER+" "+Build.MODEL+" · "+Build.SOC_MODEL;
        LinearLayout head=add(body,stack(true),0);
        add(head,label("Inkling Lab",26,INK,true),0);
        chip=label("ARM64   /   v0.9",12,MINT,true);
        chip.setBackground(bg(0xFF193738,9));chip.setPadding(dp(11),dp(7),dp(11),dp(7));
        head.addView(chip);
        text(body,device,14,INK,10);
        memory=text(body,"",13,MUTED,4);refresh();

        LinearLayout tests=card();
        add(tests,label("设备自检",17,INK,true),0);
        text(tests,"定位第 2 层的 NaN 和无穷值，检查注意力偏置，并对比完整推理。请保持前台，完成后复制日志。",13,MUTED,6);
        add(tests,control(button("偏置检查  ·  一键运行",MINT,v->start(true,true,8))),12);
        add(tests,control(button("48 层修复验证  ·  一键运行",MINT,v->start(true,true,3))),12);
        text(tests,"其他自检",13,MUTED,14);
        LinearLayout actions=add(tests,stack(true),6);
        add(actions,control(button("NPU 自检",MINT,v->start(true,true,0))),0);
        spaced(actions,control(button("CPU 自检",PANEL,v->start(true,false,0))));

        add(tests,control(button("Inkling2 混合自检  ·  NPU + CPU",LILAC,v->start(true,true,1))),10);
        add(tests,control(button("外置专家对照  ·  DSP 记录",MINT,v->start(true,true,2))),10);

        add(tests,control(button("专家矩阵与注意力边界",LILAC,v->start(true,true,4))),8);

        LinearLayout logs=card();
        LinearLayout bar=add(logs,stack(true),0);
        state=add(bar,label("等待测试",17,INK,true),0);
        TextView copy=label("复制日志",14,LILAC,true);copy.setPadding(dp(10),dp(9),0,dp(9));
        copy.setOnClickListener(v->{
            if(report.isEmpty()){toast("还没有日志");return;}
            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Inkling Lab",report));
            toast("已复制诊断日志");
        });
        bar.addView(copy);
        busy=add(logs,new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal),4);
        busy.setIndeterminate(true);busy.setVisibility(View.GONE);
        latest=text(logs,"选择自检，或在下方载入本地模型。",14,MUTED,5);
        result=text(logs,"",16,INK,12);result.setTextIsSelectable(true);result.setVisibility(View.GONE);
        logPane=add(logs,new ScrollView(this),12);logPane.getLayoutParams().height=dp(172);
        logPane.setBackground(bg(BG,10));logPane.setVisibility(View.GONE);
        logPane.setOnTouchListener((v,e)->{v.getParent().requestDisallowInterceptTouchEvent(true);return false;});
        console=label("",12,MUTED,false);console.setTypeface(Typeface.MONOSPACE);
        console.setPadding(dp(10),dp(10),dp(10),dp(10));console.setTextIsSelectable(true);logPane.addView(console);
        stop=add(logs,button("停止并释放内存",RED,v->finishRun("已停止",RED)),12);stop.setVisibility(View.GONE);

        LinearLayout llm=card();
        add(llm,label("本地文本推理",17,INK,true),0);
        text(llm,"单文件 GGUF 建议先用 0.5–3B 量化模型，或选择已拆分的常驻模型并启用外置专家。",13,MUTED,6);
        fileLabel=text(llm,"尚未选择 GGUF",14,LILAC,14);
        add(llm,control(button("选择本地 GGUF",PANEL,v->pick())),9);
        text(llm,"推理后端",13,MUTED,15);
        backend=radio(llm,"NPU · HTP0","CPU");
        text(llm,"生成上限 · tokens",13,MUTED,6);
        count=radio(llm,"64","128","256");
        LinearLayout toggles=add(llm,stack(true),0);
        chat=add(toggles,check("对话模板",true),0);fa=add(toggles,check("FA",true),0);
        external=add(llm,check("外置 MoE  ·  16 槽",false),0);
        TextView info=text(llm,"查看外置专家目录与限制  ›",13,LILAC,0);
        info.setPadding(0,dp(6),0,dp(10));info.setOnClickListener(v->explain());
        prompt=control(new EditText(this));prompt.setTextColor(INK);prompt.setTextSize(16);
        prompt.setBackground(bg(BG,10));prompt.setPadding(dp(12),dp(12),dp(12),dp(12));
        prompt.setMinLines(2);prompt.setMaxLines(6);prompt.setGravity(Gravity.TOP|Gravity.START);
        prompt.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        prompt.setText("用一句话介绍你自己。");
        add(llm,prompt,4);
        add(llm,control(button("运行推理",MINT,v->start(false,selected(backend)==0,0))),12);
        text(llm,"上下文 1024  ·  4 线程  ·  每次均重新加载",12,MUTED,10);
        text(body,"MobiInfer  /  feat/inkling2-loop-npu + XQF 修复   ·   全程离线",12,MUTED,18).setGravity(Gravity.CENTER);
    }
    private void explain(){
        new AlertDialog.Builder(this).setTitle("外置专家 · 实验模式")
        .setMessage("将该分支兼容的 16 槽、top-8 专家包放入下列目录，包含 manifest.json 和对应分片。\n\n"+
            new File(models,"experts")+"\n\n主模型可从系统文件选择器打开，也可放在 models 下。仅使用可信权重，HTP 可读原始分片，也支持清单中标明格式的 Hexagon 分片。普通单文件模型请关闭此项。")
        .setPositiveButton("知道了",null).show();
    }
    private void systemPicker(){
        Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*");
        try {startActivityForResult(i,10);}catch(ActivityNotFoundException e){toast("未找到系统文件选择器");}
    }
    private void pick(){
        File[] files=models==null?null:models.listFiles(f->f.isFile()&&f.getName().toLowerCase(Locale.ROOT).endsWith(".gguf"));
        if(files==null || files.length==0){systemPicker();return;}
        String[] options=new String[files.length+1];options[0]="浏览其他位置…";
        for(int i=0;i<files.length;i++)options[i+1]=files[i].getName();
        new AlertDialog.Builder(this).setTitle("选择模型").setItems(options,(d,i)->{
            if(i==0) systemPicker();
            else {model=Uri.fromFile(files[i-1]);name=options[i];fileLabel.setText(name);}
        }).show();
    }
    @Override protected void onActivityResult(int req,int code,Intent data){
        super.onActivityResult(req,code,data);
        if(req!=10||code!=RESULT_OK||data==null||data.getData()==null)return;
        Uri uri=data.getData();
        if(!"content".equals(uri.getScheme())){toast("请使用系统文档选择器");return;}
        model=uri;name="已选 GGUF";
        try(Cursor c=getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
            if(c!=null && c.moveToFirst())name=c.getString(0);
        }catch(Exception ignored){}
        fileLabel.setText(name);
    }
    private void append(String line){
        if(line==null || line.isEmpty())return;
        report+=line;
        if(report.length()>64000)report=report.substring(report.length()-64000);
        console.setText(report);
        String s=line.trim();latest.setText(s.substring(s.lastIndexOf('\n')+1));
        logPane.post(()->logPane.fullScroll(View.FOCUS_DOWN));
    }
    private void active(boolean run){
        for(View v:settings){v.setEnabled(!run);v.setAlpha(run?0.55f:1);}
        stop.setVisibility(run?View.VISIBLE:View.GONE);
        busy.setVisibility(run?View.VISIBLE:View.GONE);
        if(run)getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private void start(boolean test,boolean htp,int mode){
        if(job!=null)return;
        if(!test && model==null){toast("先选择一个 GGUF 文件");return;}
        if(!test && prompt.getText().toString().trim().isEmpty()){toast("请输入提示词");return;}
        File ex=new File(models,"experts");
        boolean ext=!test && external.isChecked();
        if(ext && (models==null || !new File(ex,"manifest.json").isFile())){explain();return;}
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(prompt.getWindowToken(),0);
        prompt.clearFocus();
        Bundle args=new Bundle();
        args.putBoolean("test",test);args.putBoolean("htp",htp);args.putInt("mode",mode);
        if(!test)args.putParcelable("uri",model);
        args.putString("prompt",prompt.getText().toString());
        args.putBoolean("fa",fa.isChecked());args.putBoolean("chat",chat.isChecked());
        args.putInt("limit",64<<selected(count));
        if(ext)args.putString("experts",ex.getAbsolutePath());
        active(true);state.setTextColor(MINT);
        report="";result.setVisibility(View.GONE);result.setText("");logPane.setVisibility(View.VISIBLE);
        refresh();
        started=SystemClock.elapsedRealtime();
        append("Inkling Lab 0.9 · feat/inkling2-loop-npu + xqf-fix\n"+device+"\n"+memory.getText()+"\n"+
             (htp?"HTP0":"CPU")+" · "+(mode==8?"第 2 层 · 非有限值和偏置检查":mode==4?"专家矩阵与注意力边界":mode==3?"48 层循环 · 128 专家 / top-8":mode==2?"外置专家对照 · DSP 记录":mode==1?"Inkling2 混合自检":test?"自检":name)+"\n");
        launch(args,Engine.class);
    }
    private void launch(Bundle args,Class<? extends Engine> target){
        job=new Job(args);
        try {
            job.bound=bindService(new Intent(this,target),job,BIND_AUTO_CREATE);
            if(!job.bound) {finishRun("引擎无法启动",RED);return;}
        }catch(Exception e){append(e+"\n");finishRun("未能连接引擎",RED);return;}
        refresh();page.post(()->page.smoothScrollTo(0,Math.max(0,((View)state.getParent().getParent()).getTop()-dp(20))));
    }
    private void finishRun(String title,int color) {
        Job old=job;job=null;
        if(old!=null && old.bound)unbindService(old);
        main.removeCallbacksAndMessages(null);refresh();
        state.setText(title);state.setTextColor(color);active(false);
    }
    private final class Job implements ServiceConnection {
        Bundle args;boolean bound;
        Job(Bundle b){args=b;}
        final Messenger reply=new Messenger(new Handler(Looper.getMainLooper(),m->{
            if(job!=this)return true;
            Bundle b=m.getData();
            append(b.getString("log"));
            String out=b.getString("output");
            if(out!=null && !out.isEmpty()){result.setText(out);result.setVisibility(View.VISIBLE);}
            if(m.what==6)finishRun("诊断完成，检出差异",LILAC);
            else if(m.what==4)finishRun("对照未通过",RED);
            else if(m.what==5)finishRun("重放通过，CPU 对照有差异",LILAC);
            else if(m.what==1)finishRun(args.getBoolean("test")?"自检通过":"推理完成",MINT);
            else if(m.what==2)finishRun("运行失败",RED);
            else if(m.what==3)finishRun("未确认 NPU 卸载",LILAC);
            return true;
        }));
        @Override public void onServiceConnected(ComponentName n,IBinder binder){
            if(job!=this)return;
            Message m=Message.obtain(null,1);m.setData(args);m.replyTo=reply;
            try{new Messenger(binder).send(m);}catch(RemoteException e){onServiceDisconnected(n);}
        }
        @Override public void onServiceDisconnected(ComponentName n){
            if(job==this){
                append("推理进程已退出，可能是驱动异常、内存压力或原生断言。请复制日志并尝试 CPU 自检。\n");
                finishRun("引擎已退出",RED);
            }
        }
        @Override public void onBindingDied(ComponentName n){onServiceDisconnected(n);}
    }
    @Override protected void onDestroy(){
        if(job!=null)finishRun("停止",RED);
        super.onDestroy();
    }
}
