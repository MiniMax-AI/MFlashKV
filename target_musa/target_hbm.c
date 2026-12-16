/* Allocation owner only: no per-I/O work or MUSA kernels on staging buffers. */
#include <musa.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "local_uapi.h"

static volatile sig_atomic_t stopping;
static void stop_signal(int signal) { (void)signal; stopping=1; }
static bool musa_ok(MUresult status,const char *operation)
{
    const char *name="unknown";
    if(status==MUSA_SUCCESS)return true;
    muGetErrorName(status,&name);
    fprintf(stderr,"%s: %s\n",operation,name);return false;
}
static int number(const char *text,int maximum)
{
    char *end;
    long value;
    errno=0;value=strtol(text,&end,10);
    if(errno || !*text || *end || value<0 || value>maximum)return -1;
    return value;
}
int main(int argc,char **argv)
{
    const size_t bytes=MFLASHKV_LOCAL_PADDED_BYTES;
    MUdevice device;
    MUcontext context;
    MUdeviceptr buffers[MFLASHKV_QPS]={};
    bool selected[MFLASHKV_QPS]={},bound=false,probe;
    int gpu,index=0,fd=-1,export_fd=-1,supported=0,result=1;
    unsigned int i,count=0,sync=1;
    unsigned long long export_flags=MU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE;
    struct sigaction action={};
    struct mflashkv_request request={};
    if(argc<3) {
        fprintf(stderr,"target_hbm GPU INDEX [QID ...] | target_hbm probe GPU\n");
        return 2;
    }
    probe=!strcmp(argv[1],"probe");
    gpu=number(argv[probe?2:1],65535);
    if(gpu<0 || (probe && argc!=3))return 2;
    if(!probe) {
        index=number(argv[2],MFLASHKV_MAX_TARGETS-1);if(index<0)return 2;
        for(int n=3;n<argc;n++) {
            int qid=number(argv[n],MFLASHKV_QPS);
            if(qid<=0 || selected[qid-1])return 2;
            selected[qid-1]=true;
        }
    }else selected[0]=true;
    action.sa_handler=stop_signal;sigemptyset(&action.sa_mask);
    sigaction(SIGINT,&action,NULL);sigaction(SIGTERM,&action,NULL);
    if(!musa_ok(muInit(0),"muInit") ||
       !musa_ok(muDeviceGet(&device,gpu),"muDeviceGet") ||
       !musa_ok(muDeviceGetAttribute(&supported,MU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED,device),"DMA-BUF support") ||
       !supported) { fprintf(stderr,"GPU DMA-BUF export is required\n");return 1; }
    if(!musa_ok(muDevicePrimaryCtxRetain(&context,device),"muDevicePrimaryCtxRetain"))return 1;
    if(!musa_ok(muCtxSetCurrent(context),"muCtxSetCurrent"))goto cleanup;
    if(!probe) {
        fd=open(getenv("MFLASHKV_TARGET_DEVICE")?getenv("MFLASHKV_TARGET_DEVICE"):"/dev/mflashkv_target",O_RDWR|O_CLOEXEC);
        if(fd<0){perror("open target");goto cleanup;}
        if(argc==3) {
            request.index=index;request.qid=1;
            if(ioctl(fd,MFLASHKV_QUERY,&request)){perror("query target queues");goto cleanup;}
            if(!request.initialized_qps || request.initialized_qps>MFLASHKV_QPS) {
                fprintf(stderr,"invalid initialized queue count: %u\n",request.initialized_qps);
                goto cleanup;
            }
            for(i=0;i<request.initialized_qps;i++)selected[i]=true;
        }
    }
    for(i=0;i<MFLASHKV_QPS;i++)if(selected[i]) {
        struct mflashkv_hbm_request h={.index=index,.qid=i+1};
        MUresult exported;
        if(stopping)goto cleanup;
        if(!musa_ok(muMemAlloc(&buffers[i],bytes),"muMemAlloc") ||
           !musa_ok(muPointerSetAttribute(&sync,MU_POINTER_ATTRIBUTE_SYNC_MEMOPS,buffers[i]),"SYNC_MEMOPS") ||
           !musa_ok(muMemsetD8(buffers[i],0,MFLASHKV_QUEUE_BYTES),"initialize SQ/CQ") ||
           !musa_ok(muMemsetD8(buffers[i]+MFLASHKV_QUEUE_BYTES,0xa5,MFLASHKV_DATA_BYTES),"initialize HBM data") ||
           !musa_ok(muCtxSynchronize(),"initialize synchronization"))goto cleanup;
        exported=muMemGetHandleForAddressRange(&export_fd,buffers[i],bytes,
            MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,export_flags);
        if(exported==MUSA_ERROR_NOT_SUPPORTED && export_flags) {
            /* Older exporters can share the same device allocation without the
             * optional forced-PCIe flag. Both importing devices must still map
             * this GPU DMA-BUF successfully; no CPU allocation is substituted. */
            export_flags=0;
            exported=muMemGetHandleForAddressRange(&export_fd,buffers[i],bytes,
                MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,export_flags);
        }
        if(!musa_ok(exported,"export GPU DMA-BUF"))goto cleanup;
        if(!probe) {
            h.dma_buf_fd=export_fd;
            if(ioctl(fd,MFLASHKV_SET_HBM,&h)){perror("MFLASHKV_SET_HBM");goto cleanup;}
            bound=true;
        }
        close(export_fd);export_fd=-1;++count;
    }
    printf("HBM READY: gpu=%d index=%d buffers=%u bytes=%zu probe=%d export=%s\n",
           gpu,index,count,count*bytes,probe,export_flags?"pcie":"default");fflush(stdout);
    result=0;
    while(!probe && !stopping) {
        sleep(1);
        request.index=index;
        for(i=0;i<MFLASHKV_QPS && !selected[i];i++);
        request.qid=i+1;
        if(ioctl(fd,MFLASHKV_QUERY,&request)) {
            if(errno!=ENODEV){perror("query HBM target");result=1;}
            break;
        }
    }
cleanup:
    /* Never release the MUSA allocation while SSD/RNIC DMA could still use it.
     * A failed stop deliberately keeps this owner alive for recovery. */
    if(bound) {
        memset(&request,0,sizeof(request));request.index=index;
        while(ioctl(fd,MFLASHKV_STOP,&request)) {
            perror("HBM stop failed; allocation retained, retrying");sleep(1);
        }
    }
    if(fd>=0)close(fd);
    if(export_fd>=0)close(export_fd);
    for(i=0;i<MFLASHKV_QPS;i++)if(buffers[i])
        if(!musa_ok(muMemFree(buffers[i]),"muMemFree"))result=1;
    if(!musa_ok(muDevicePrimaryCtxRelease(device),"muDevicePrimaryCtxRelease"))result=1;
    return result;
}
