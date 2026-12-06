"""PC SSH launcher. Credentials are prompted and never saved."""
import argparse,getpass,json,shlex,warnings,webbrowser,time,uuid
from pathlib import Path
from cryptography.utils import CryptographyDeprecationWarning
warnings.filterwarnings('ignore',category=CryptographyDeprecationWarning)
import paramiko

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='10.10.11.4');p.add_argument('--user',default='sunrise')
    p.add_argument('--actuate',action='store_true');p.add_argument('--trials',type=int,default=20)
    p.add_argument('--deploy-root',default='/home/sunrise/kendama/deployments/vision_rgb_encoder_20261206');a=p.parse_args()
    if not 1<=a.trials<=20:raise ValueError('trials must be 1..20')
    password=getpass.getpass('板子SSH密码（不保存）: ')
    c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(a.host,username=a.user,password=password,look_for_keys=False,allow_agent=False,timeout=10,auth_timeout=15,banner_timeout=15)
    try:
        launch_id=uuid.uuid4().hex
        args=[a.deploy_root+'/.venv/bin/python',a.deploy_root+'/project/board/start_vision.py','--deploy-root',a.deploy_root,'--trials',str(a.trials),'--launch-id',launch_id]
        if a.actuate:args+=['--actuate']
        logfile=a.deploy_root+'/evidence/vision_launcher_'+launch_id+'.log'
        command='nohup '+' '.join(shlex.quote(x) for x in args)+' > '+shlex.quote(logfile)+' 2>&1 < /dev/null & echo $!'
        _,out,err=c.exec_command(command,timeout=10);pid=out.read().decode().strip();error=err.read().decode()
        if out.channel.recv_exit_status()!=0:raise RuntimeError(error)
        print('已发出启动请求，正在读取板端状态；日志：',logfile,flush=True)
        statusfile=a.deploy_root+'/evidence/launch_requests/'+launch_id+'.json';s=c.open_sftp()
        try:
            finish=time.monotonic()+30;state=None
            while time.monotonic()<finish:
                try:
                    with s.open(statusfile) as f:state=json.load(f)
                except FileNotFoundError:pass
                if state and state['phase'] in ('failed','holding_fault'):
                    raise RuntimeError(state.get('error') or state.get('report',{}).get('error') or str(state))
                if state and state['phase'] in ('preview_running','controller_active','finished_holding'):break
                time.sleep(.25)
            else:raise RuntimeError('30秒内未确认控制器或预览启动，请查看日志；不要重复点击启动。状态：'+str(state))
        finally:s.close()
        print('板端确认：',json.dumps(state,ensure_ascii=False))
        print('模式：','真实动作，最多20轮，结束后保持使能' if a.actuate else '只读推理预览')
        webbrowser.open('http://'+a.host+':8083/')
    finally:c.close()

if __name__=='__main__':main()
