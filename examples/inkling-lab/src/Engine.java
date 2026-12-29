package org.mobiinfer.inklab;

import android.app.Service;
import android.content.Intent;
import android.os.*;
import java.io.*;
import java.nio.charset.StandardCharsets;

public class Engine extends Service {
    private static native int run(boolean htp, int mode, byte[] lib, byte[] fixture, int fd, byte[] prompt,
                                      byte[] experts, int limit, boolean chat, boolean fa);
    private static native byte[] read(boolean text);

    private final Handler main = new Handler(Looper.getMainLooper());
    private boolean started, loaded, done;
    private Messenger client;
    private String lastOutput = "";

    private static byte[] utf(String s) {return s.getBytes(StandardCharsets.UTF_8);}
    private void send(String log, String text, int code) {
        Message m=Message.obtain(null,code);
        m.getData().putString("log",log);
        if(text!=null) m.getData().putString("output",text);
        try {client.send(m);} catch(RemoteException gone) {exitEngine();}
    }
    private void poll() {
        if(done) return;
        if(loaded) {
            String s=new String(read(false),StandardCharsets.UTF_8);
            String out=new String(read(true),StandardCharsets.UTF_8);
            if(!s.isEmpty() || !out.equals(lastOutput)) {
                if(out.length()>32000) out=out.substring(out.length()-32000);
                send(s,out,0);
                lastOutput=out;
            }
        }
        main.postDelayed(this::poll,180);
    }
    private void finish(int code,String message) {
        if(loaded) poll();
        done=true;
        send(message,null,code);
    }
    private void fixture(String path,File target) throws IOException {
        String[] items=getAssets().list(path);
        if(items!=null && items.length>0) {
            if(!target.isDirectory() && !target.mkdirs()) throw new IOException("无法创建自检目录");
            for(String file:items) fixture(path+"/"+file,new File(target,file));
        } else {
            try(InputStream src=getAssets().open(path); OutputStream dst=new FileOutputStream(target)) {
                byte[] buf=new byte[32768]; int n;
                while((n=src.read(buf))>0) dst.write(buf,0,n);
            }
        }
    }
    // Without a backend_layout, these are raw GGUF bytes. Marking them as
    // already tiled can silently corrupt inference for equal-stride formats.
    private static void selectLayout(String experts) throws Exception {
        String layout="";
        try(android.util.JsonReader r=new android.util.JsonReader(new InputStreamReader(
                new FileInputStream(new File(experts,"manifest.json")),StandardCharsets.UTF_8))){
            r.beginObject();
            while(r.hasNext()){
                if(r.nextName().equals("backend_layout"))layout=r.nextString();
                else r.skipValue();
            }
            r.endObject();
        }
        if(layout.isEmpty()) android.system.Os.unsetenv("LLAMA_MOE_HTP_PACKED_DIR");
        else if(layout.equals("hexagon-tiled-v1") || layout.equals("hexagon-tiled-q3k-compact-v1"))
            android.system.Os.setenv("LLAMA_MOE_HTP_PACKED_DIR",experts,true);
        else throw new IOException("不支持的外置专家布局");
    }
    private void work(Bundle b) {
        try {
            if(!b.getBoolean("test") && b.getBoolean("htp") && !b.getString("experts","").isEmpty())
                selectLayout(b.getString("experts"));
            System.loadLibrary("mobiinfer");
            main.post(()->{loaded=true;poll();});
            File dir=new File(getCacheDir(),"fixture");
            boolean test=b.getBoolean("test"),htp=b.getBoolean("htp");
            int mode=b.getInt("mode");
            if(test && (mode==3 || mode==8)) {
                dir=new File(getCacheDir(),"loop48");
                fixture("loop48",dir);
            } else if(test && (!htp || mode==1 || mode==2)) fixture("fixture",dir);
            int status;
            try(ParcelFileDescriptor p=test?null:getContentResolver().openFileDescriptor(b.getParcelable("uri",android.net.Uri.class),"r")){
                if(!test && p==null) throw new IOException("无法打开模型");
                status=run(htp,mode,utf(getApplicationInfo().nativeLibraryDir),utf(dir.getPath()),test?-1:p.getFd(),
                    utf(b.getString("prompt","")),utf(b.getString("experts","")),b.getInt("limit"),
                    b.getBoolean("chat"),b.getBoolean("fa"));
            }
            main.post(()->finish(status,""));
        } catch(Throwable t) {main.post(()->finish(2,t.toString()+"\n"));}
    }
    private final Messenger inbox=new Messenger(new Handler(Looper.getMainLooper(),m->{
        if(!started && m.replyTo!=null) {
            started=true;
            client=m.replyTo;
            Bundle args=new Bundle(m.getData());
            new Thread(()->work(args),"inference").start();
        }
        return true;
    }));
    @Override public IBinder onBind(Intent i){return inbox.getBinder();}
    // The GGML registry is process-global. A clean worker isolates vendor driver failures
    // and frees model, KV and DSP resources between CPU and HTP runs.
    private void exitEngine(){android.os.Process.killProcess(android.os.Process.myPid());}
    @Override public boolean onUnbind(Intent i){exitEngine();return false;}
}
