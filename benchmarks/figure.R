# Rscript benchmarks/figure.R benchmarks performance
suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(grid)
})
args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args)) args[1] else "benchmarks"
stem <- if (length(args) >= 2) args[2] else "performance"
read_table <- function(name) {
  read.csv(file.path(data_dir, name), check.names = FALSE, fileEncoding = "UTF-8-BOM")
}
ext <- read_table("results.csv")
dev <- read_table("components.csv")
mem <- read_table("peak_memory.csv")
pairs <- read_table("plot_pairs.csv")
ids <- c("GSE172577", "GSE181919", "GSE103322")
big <- subset(ext, mode == "layers" & genes == 320)
routes <- c("origin", "template_only", "effect_only", "core", "cached", "full")
small <- subset(dev, mode == "layers" & genes == 192 & cells == 4000 & max_order == 1)
w <- subset(pairs, series == "weight")
curves <- subset(pairs, series != "weight" & dataset == ids[1])
stopifnot(nrow(big)==9, nrow(mem)==18, nrow(small)==18, nrow(curves)==60,
          nrow(w)==sum(big$original_edges[big$rep==1]), all(pairs$original==pairs$optimized))

# Compare like-for-like inputs. Ranges are from three technical repeats.
stat <- function(v) c(lo=min(v), mid=median(v), hi=max(v))
summarize_pair <- function(data_id, is_memory) {
  d <- subset(big, dataset == data_id)
  m <- subset(mem, dataset == data_id)
  tup <- if(is_memory) split(m$peak_mib, m$route) else list(origin=d$original_wall_s, full=d$fast_wall_s)
  a <- stat(tup$origin); b <- stat(tup$full)
  note <- if(is_memory) sprintf("\u2212%.1f%%", 100*(1-b[2]/a[2])) else sprintf("%.2f\u00d7",a[2]/b[2])
  data.frame(id=data_id,y=4-match(data_id,ids),label=note,
             orig=a[2],fast=b[2],olo=a[1],ohi=a[3],flo=b[1],fhi=b[3],row.names=NULL)
}
speed <- do.call(rbind,lapply(ids, function(id) {
  s <- subset(ext, mode == "layers" & dataset == id)
  s$class <- ifelse(s$genes==320,3L,ifelse(s$cells==4000,1L,2L))
  do.call(rbind,lapply(1:3,function(k){
    v <- s[s$class==k,]
    data.frame(id=id, size=factor(k, levels=1:3), y=4-match(id,ids)+(2-k)*.235,
               lo=min(v$ratio),hi=max(v$ratio),mid=median(v$original_wall_s)/median(v$fast_wall_s))
  }))
}))
ab <- do.call(rbind,lapply(routes, function(nm) {
  v <- stat(small$wall_s[small$route==nm])
  data.frame(y=7-match(nm,routes),lo=v[1],mid=v[2],hi=v[3],route=nm,row.names=NULL)
}))
ink <- "#192E42"; ref <- "#405780"; opt <- "#008374"; dimcol <- "#697C90"
soft <- "#B7C6CF"; gridcol <- "#E6EBF0"; accent <- "#B15D22"
face <- "Arial"
base <- theme_classic(base_family=face,base_size=8) +
  theme(axis.text=element_text(colour=ink,size=7.2),axis.title=element_text(colour=ink,size=7.8),
        axis.line=element_line(colour="#637384",linewidth=.27),
        axis.ticks=element_line(colour="#637384",linewidth=.24),axis.ticks.length=unit(1.1,"mm"),
        axis.title.x=element_text(margin=margin(t=4)),
        axis.title.y=element_text(margin=margin(r=4)),
        plot.title.position="plot",plot.title=element_text(size=9,face="bold",colour=ink,
                       margin=margin(b=4,l=14),hjust=0),
        plot.tag=element_text(size=10,face="bold",colour=ink,hjust=0,vjust=1),
        plot.tag.position=c(0,1),plot.margin=margin(5,8,6,6),
        legend.title=element_blank(),legend.text=element_text(size=7,colour=ink),
        legend.background=element_blank(),legend.key=element_blank(),
        legend.key.size=unit(3.6,"mm"),legend.spacing.x=unit(1,"mm"),
        legend.margin=margin(0,0,0,0),legend.box.margin=margin(0,0,0,0))
theme_set(base)
rows <- theme(axis.line.y=element_blank(),axis.ticks.y=element_blank(),
              axis.text.y=element_text(margin=margin(r=4)))
guides_to <- function(at,lo,hi) {
  annotate("segment",x=at,xend=at,y=lo,yend=hi,colour=gridcol,linewidth=.23)
}
y_ids <- function(lim=c(.53,3.89)) scale_y_continuous(limits=lim,breaks=1:3,labels=rev(ids),expand=c(0,0))
pair_plot <- function(is_mem=FALSE) {
  ds <- do.call(rbind,lapply(ids,summarize_pair,is_memory=is_mem))
  xx <- if(is_mem) list(c(360,555),seq(375,500,25),536,"Peak working set (MiB)") else
                     list(c(0,27.7),seq(0,20,5),25,"Elapsed time (s)")
  ggplot(ds,aes(y=y))+
    guides_to(xx[[2]],.53,3.28)+
    geom_segment(aes(x=fast,xend=orig,yend=y),linewidth=.65,colour=soft)+
    geom_segment(aes(x=olo,xend=ohi,yend=y),linewidth=.56,colour=ref)+
    geom_segment(aes(x=flo,xend=fhi,yend=y),linewidth=.56,colour=opt)+
    geom_point(aes(x=orig),shape=15,size=2.35,colour=ref)+
    geom_point(aes(x=fast),shape=16,size=2.55,colour=opt)+
    geom_text(aes(x=xx[[3]],label=label),family=face,colour=opt,fontface="bold",size=2.7)+
    annotate("text",x=ds$orig[1],y=3.55,label="Original",size=2.65,family=face,colour=ref)+
    annotate("text",x=ds$fast[1],y=3.55,label="Optimized",size=2.65,family=face,colour=opt)+
    scale_x_continuous(limits=xx[[1]],breaks=xx[[2]],expand=c(0,0)) + y_ids() +
    labs(title=if(is_mem) "Peak memory" else "Network reconstruction",x=xx[[4]],y=NULL)+rows
}
a <- pair_plot()
b <- pair_plot(TRUE)
szlab <- c("4,000 \u00d7 192","N \u00d7 192","N \u00d7 320")
c1 <- ggplot(speed,aes(x=mid,y=y,colour=size,shape=size))+
  guides_to(seq(3.5,7,.5),.49,3.35)+
  geom_segment(aes(x=lo,xend=hi,yend=y),linewidth=.48)+geom_point(size=2)+
  scale_shape_manual(values=c(15,17,16),labels=szlab)+
  scale_colour_manual(values=c(ref,accent,opt),labels=szlab)+
  scale_x_continuous(limits=c(3.41,7.27),breaks=seq(3.5,7,.5),expand=c(0,0))+
  scale_y_continuous(limits=c(.49,3.99),breaks=1:3,
    labels=rev(paste0(ids,"\nN = ",format(big$cells[match(ids,big$dataset)],big.mark=",",trim=TRUE))),expand=c(0,0))+labs(x="Speedup (\u00d7)",y=NULL,title="Scaling with cells and genes")+
  rows+theme(legend.position="inside",legend.position.inside=c(.5,.926),legend.direction="horizontal")
ab$col <- c(ref,rep(dimcol,4),opt)
d <- ggplot(ab,aes(x=mid,y=y))+
  guides_to(0:7,.45,6.55)+
  geom_segment(aes(x=lo,xend=hi,yend=y,colour=col),linewidth=.55)+
  geom_point(aes(colour=col,shape=route),size=2.15)+scale_colour_identity()+
  scale_shape_manual(values=setNames(c(15,16,16,16,16,16),routes),guide="none")+
  scale_y_continuous(limits=c(.45,6.55),breaks=6:1,
      labels=c("Original","Solver template","Active blocks","Both","Both + cache","Full"),expand=c(0,0))+
  scale_x_continuous(limits=c(0,7.7),breaks=0:7,expand=c(0,0))+
  labs(title="Component benchmark",x="Elapsed time (s)",y=NULL)+rows
signed <- function(v) asinh(v/.2)
at <- c(-100,-10,-1,0,1,10,100)
lims <- signed(c(-135,135))
e <- ggplot(w,aes(x=signed(original),y=signed(optimized)))+
  geom_abline(intercept=0,slope=1,linewidth=.4,linetype="dashed",colour=dimcol)+
  geom_point(shape=16,colour=opt,alpha=.57,size=1.15)+
  scale_x_continuous(breaks=signed(at),labels=at,limits=lims,expand=c(0,0))+
  scale_y_continuous(breaks=signed(at),labels=at,limits=lims,expand=c(0,0))+
  labs(title="Edge weights", x="Original weight",y="Optimized weight")+
  theme(panel.grid.major=element_line(colour=gridcol,linewidth=.22))
f <- ggplot(curves,aes(x=ei,group=series))+
  geom_hline(yintercept=0,linewidth=.32,colour=soft)+
  geom_line(aes(y=original,colour="Original"),linewidth=.56)+
  geom_point(aes(y=optimized,colour="Optimized"),shape=21,fill="white",size=1.24,stroke=.47)+
  scale_colour_manual(values=c(Original=ref,Optimized=opt),breaks=c("Original","Optimized"))+
  scale_x_continuous(breaks=seq(4.6,5.4,.2),limits=c(4.55,5.425),expand=c(0,0))+
  scale_y_continuous(limits=c(-140,70),breaks=c(-120,-90,-60,-30,0,30,60),expand=c(0,0))+
  labs(title="Edge contributions", x="ln(1 + EI)",y="Contribution")+
  theme(legend.position="inside",legend.position.inside=c(.225,.185),
        legend.key.width=unit(6,"mm"),legend.direction="vertical")
fig <- wrap_plots(a,b,c1,d,e,f,ncol=2,byrow=TRUE,heights=c(1,1.12,1.28))+
  plot_annotation(tag_levels="a",theme=theme(plot.margin=margin(3,3,2,3)))
W <- 183/25.4; H <- 161/25.4

paths <- paste0(stem, c(".pdf", ".png"))
if (any(file.exists(paths))) stop("Choose a new output stem to preserve existing files.")
draw_pdf <- function() {
  grDevices::cairo_pdf(paths[1], width = W, height = H, family = face, bg = "white")
  on.exit(dev.off())
  grid.newpage()
  grid.draw(patchworkGrob(fig))
}
draw_pdf()
page <- pdftools::pdf_render_page(paths[1], page = 1, dpi = 320)
invisible(png::writePNG(page, paths[2]))
