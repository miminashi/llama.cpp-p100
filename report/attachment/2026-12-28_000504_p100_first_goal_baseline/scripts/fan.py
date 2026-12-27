import os,json,ssl,urllib.request,base64,subprocess,time
k=next(x for x in os.environ if x.startswith('ILO_') and 'P100' in x and x.endswith('_HOST'))
b=k[:-5]; h,u,p=(os.environ[b+s] for s in('_HOST','_USER','_PASS')); c=ssl._create_unverified_context()
t0=time.time(); f=open('/tmp/claude-1000/s/953356803067/scratchpad/fan.log','w')
while time.time()-t0<780:
    try:
        r=urllib.request.Request(f'https://{h}/redfish/v1/Chassis/1/Thermal',headers={'Authorization':'Basic '+base64.b64encode(f'{u}:{p}'.encode()).decode()})
        fans=[x.get('Reading') or x.get('CurrentReading') for x in json.load(urllib.request.urlopen(r,context=c,timeout=15))['Fans']][:4]
    except Exception as e: fans=repr(e)[:60]
    try: g=subprocess.run(['ssh','-n','t120h-p100','nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20).stdout.strip().replace('\n',' | ')
    except Exception as e: g=repr(e)[:60]
    print(int(time.time()-t0),'fans',fans,'gpu',g,file=f,flush=True); time.sleep(8)
