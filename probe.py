import ctypes, os, subprocess, sys, time, json, winreg
from ctypes import wintypes
k=ctypes.WinDLL('kernel32',use_last_error=True); a=ctypes.WinDLL('advapi32',use_last_error=True); u=ctypes.WinDLL('user32')
k.OpenProcess.restype=wintypes.HANDLE; k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
k.GetCurrentProcess.restype=wintypes.HANDLE
a.OpenProcessToken.argtypes=[wintypes.HANDLE,wintypes.DWORD,ctypes.POINTER(wintypes.HANDLE)]
a.GetTokenInformation.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
def tok(pid,cls):
    h=k.GetCurrentProcess() if pid is None else k.OpenProcess(0x1000,False,pid)
    if not h: return None
    t=wintypes.HANDLE()
    if not a.OpenProcessToken(h,8,ctypes.byref(t)): return 'tokfail'
    v=wintypes.DWORD();s=wintypes.DWORD()
    if not a.GetTokenInformation(t,cls,ctypes.byref(v),4,ctypes.byref(s)): return 'gtifail'
    return v.value
def sess(pid):
    s=wintypes.DWORD(); return s.value if k.ProcessIdToSessionId(pid,ctypes.byref(s)) else None
r={}
key=winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System')
for n in ('EnableLUA','FilterAdministratorToken','ConsentPromptBehaviorAdmin'):
    try: r[n]=winreg.QueryValueEx(key,n)[0]
    except OSError: r[n]='absent'
r['self']=dict(pid=os.getpid(),elev=tok(None,20),etype=tok(None,18),session=sess(os.getpid()))
r['user']=subprocess.run(['whoami','/user'],capture_output=True).stdout.decode('mbcs','replace')
r['integrity']=[l for l in subprocess.run(['whoami','/groups'],capture_output=True).stdout.decode('mbcs','replace').splitlines() if 'Mandatory' in l]
hw=u.GetShellWindow(); pid=wintypes.DWORD()
if hw: u.GetWindowThreadProcessId(hw,ctypes.byref(pid))
r['shell_window']=hw; r['shell_pid']=pid.value
out=subprocess.run(['tasklist','/v','/fo','csv'],capture_output=True).stdout.decode('mbcs','replace')
r['explorer']=[l for l in out.splitlines() if 'explorer' in l.lower() or 'Runner' in l]
if pid.value: r['shell_tok']=dict(elev=tok(pid.value,20),etype=tok(pid.value,18),session=sess(pid.value))
# scheduled task probe: InteractiveToken + LeastPrivilege for this user
import tempfile
d=tempfile.mkdtemp(); outf=os.path.join(d,'out.json')
rep=os.path.join(d,'rep.py')
open(rep,'w').write(open(__file__).read().split('#REPORTER')[1].replace('OUTF',repr(outf)))
user=os.environ.get('USERDOMAIN','')+'\\'+os.environ['USERNAME']
xml=f'''<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.4" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
<Principals><Principal id="Author"><UserId>{user}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
<Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries><AllowStartOnDemand>true</AllowStartOnDemand><Enabled>true</Enabled><ExecutionTimeLimit>PT0S</ExecutionTimeLimit></Settings>
<Actions Context="Author"><Exec><Command>{sys.executable}</Command><Arguments>"{rep}"</Arguments></Exec></Actions></Task>'''
xp=os.path.join(d,'t.xml'); open(xp,'w',encoding='utf-16').write(xml)
c=subprocess.run(['schtasks','/Create','/F','/TN','HermesProbe159572','/XML',xp],capture_output=True); r['create']=(c.returncode,c.stdout.decode('mbcs','replace'),c.stderr.decode('mbcs','replace'))
c=subprocess.run(['schtasks','/Run','/TN','HermesProbe159572'],capture_output=True); r['run']=(c.returncode,c.stdout.decode('mbcs','replace'),c.stderr.decode('mbcs','replace'))
for _ in range(30):
    if os.path.exists(outf): break
    time.sleep(1)
r['task_child']=open(outf).read() if os.path.exists(outf) else 'NO OUTPUT'
subprocess.run(['schtasks','/Delete','/F','/TN','HermesProbe159572'],capture_output=True)
print('RESULT',json.dumps(r,indent=1))
#REPORTER
import ctypes,os,json
from ctypes import wintypes
k=ctypes.WinDLL('kernel32');a=ctypes.WinDLL('advapi32')
k.GetCurrentProcess.restype=wintypes.HANDLE
a.OpenProcessToken.argtypes=[wintypes.HANDLE,wintypes.DWORD,ctypes.POINTER(wintypes.HANDLE)]
a.GetTokenInformation.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
t=wintypes.HANDLE();a.OpenProcessToken(k.GetCurrentProcess(),8,ctypes.byref(t))
def g(c):
    v=wintypes.DWORD();s=wintypes.DWORD();a.GetTokenInformation(t,c,ctypes.byref(v),4,ctypes.byref(s));return v.value
s=wintypes.DWORD();k.ProcessIdToSessionId(os.getpid(),ctypes.byref(s))
open(OUTF,'w').write(json.dumps(dict(elev=g(20),etype=g(18),session=s.value)))
